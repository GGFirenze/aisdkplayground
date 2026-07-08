import "dotenv/config";
import express, { type Request, type Response } from "express";
import { fileURLToPath } from "url";
import { dirname, join } from "path";
import { AmplitudeAI, AIConfig, OpenAI, trackScore, type ChatCompletionResponse } from "@amplitude/ai";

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

      const response = (await openai.chat.completions.create(
        {
          model: process.env.OPENROUTER_MODEL ?? "openrouter/auto",
          messages,
          max_tokens: 512,
        },
        // Wrapper auto-tracks user messages from `messages`; we already call
        // s.trackUserMessage() above, so disable it here to avoid emitting
        // two [Agent] User Message events per turn (breaks turn pairing).
        { trackInputMessages: false },
      )) as ChatCompletionResponse;

      return response.choices[0].message.content ?? "";
    });

    await ai.flush();
    res.json({ response: result });
  } catch (err: unknown) {
    console.error("Chat error:", err);
    // Flush here too: the wrapper buffers an error [Agent] AI Response when the
    // LLM call throws. Without this flush those events are lost — which is why
    // failed turns showed no AI Response in Agent Analytics.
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
