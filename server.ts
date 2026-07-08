import "dotenv/config";
import express, { type Request, type Response } from "express";
import { fileURLToPath } from "url";
import { dirname, join } from "path";
import { AmplitudeAI, AIConfig, OpenAI, trackScore } from "@amplitude/ai";
import type OpenAISDK from "openai";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = __dirname.endsWith("/dist") ? join(__dirname, "..") : __dirname;

const ai = new AmplitudeAI({
  apiKey: process.env.AMPLITUDE_AI_API_KEY!,
  config: new AIConfig({ debug: true }),
});

const openai = new OpenAI({
  amplitude: ai,
  apiKey: process.env.OPENROUTER_API_KEY!,
  baseUrl: "https://openrouter.ai/api/v1",
});

// Underlying (unwrapped) OpenAI client. We call this directly and track the AI
// response manually with trackAiMessage() so we own the [Agent] Message ID and
// can link user-feedback [Agent] Score events back to the exact response.
const rawOpenAI = openai.client as unknown as OpenAISDK;

const agent = ai.agent("sandbox-chatbot", {
  description: "A sandbox chatbot for testing the Amplitude AI SDK",
});

const app = express();
app.use(express.json());
app.use(express.static(join(rootDir, "public")));

interface ChatRequest {
  message: string;
  sessionId: string;
  userId: string;
  history: Array<{ role: "user" | "assistant"; content: string }>;
}

app.post("/api/chat", async (req: Request, res: Response) => {
  const { message, sessionId, userId, history } = req.body as ChatRequest;

  const session = agent.session({ userId, sessionId });

  try {
    const result = await session.run(async (s) => {
      s.trackUserMessage(message);

      const messages: Array<{ role: "system" | "user" | "assistant"; content: string }> = [
        {
          role: "system",
          content:
            "You are a friendly, helpful assistant. Keep responses concise (2-3 sentences) unless the user asks for detail.",
        },
        ...history.map((m) => ({ role: m.role, content: m.content })),
        { role: "user" as const, content: message },
      ];

      const model = process.env.OPENROUTER_MODEL ?? "openrouter/auto";
      const startedAt = Date.now();
      const response = await rawOpenAI.chat.completions.create({
        model,
        messages,
        max_tokens: 512,
      });
      const latencyMs = Date.now() - startedAt;

      const content = response.choices[0]?.message?.content ?? "";

      // Manual tracking -> returns the [Agent] Message ID we hand back to the
      // client so thumbs up/down can target this exact AI response.
      const messageId = s.trackAiMessage(content, response.model ?? model, "openrouter", latencyMs, {
        inputTokens: response.usage?.prompt_tokens,
        outputTokens: response.usage?.completion_tokens,
        totalTokens: response.usage?.total_tokens,
      });

      return { content, messageId };
    });

    await ai.flush();
    res.json({ response: result.content, messageId: result.messageId });
  } catch (err: unknown) {
    console.error("Chat error:", err);
    // Flush here too: pending [Agent] events are buffered when the LLM call
    // throws. Without this flush those events are lost, which is why failed
    // turns showed no data in Agent Analytics.
    await ai.flush();
    const errorMessage = err instanceof Error ? err.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

app.post("/api/score", async (req: Request, res: Response) => {
  const { userId, sessionId, messageId, value } = req.body as {
    userId: string;
    sessionId: string;
    messageId: string;
    value: number;
  };

  trackScore({
    amplitude: ai.amplitude,
    userId,
    sessionId,
    name: "user-feedback",
    value,
    targetId: messageId,
    targetType: "message",
    source: "user",
  });
  await ai.flush();
  res.json({ ok: true });
});

const PORT = process.env.PORT ?? 3000;
app.listen(PORT, () => {
  console.log(`Sandbox running at http://localhost:${PORT}`);
});
