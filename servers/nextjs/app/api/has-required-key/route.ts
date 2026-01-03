import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    // Check LLM configuration from the backend API
    const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";
    const response = await fetch(`${backendUrl}/api/v1/ppt/slide-to-html/llm-config`, {
      method: "GET",
      headers: {
        "Content-Type": "application/json",
      },
    });

    if (response.ok) {
      const data = await response.json();
      return NextResponse.json({
        hasKey: data.has_llm_configured,
        provider: data.provider,
        model: data.model,
        supportsVision: data.supports_vision,
        visionWarning: data.vision_warning,
      });
    }
  } catch (error) {
    console.error("Error checking LLM config:", error);
  }

  // Fallback: check environment variables directly
  const llmProvider = process.env.LLM || "";
  
  // Check if any LLM provider is configured
  let hasKey = false;
  let provider = llmProvider;
  
  switch (llmProvider.toLowerCase()) {
    case "openai":
      hasKey = Boolean(process.env.OPENAI_API_KEY?.trim());
      break;
    case "google":
      hasKey = Boolean(process.env.GOOGLE_API_KEY?.trim());
      break;
    case "anthropic":
      hasKey = Boolean(process.env.ANTHROPIC_API_KEY?.trim());
      break;
    case "ollama":
      // Ollama doesn't require an API key
      hasKey = true;
      break;
    case "custom":
      hasKey = Boolean(process.env.CUSTOM_LLM_URL?.trim());
      break;
    default:
      // Check if any key is set
      hasKey = Boolean(
        process.env.OPENAI_API_KEY?.trim() ||
        process.env.GOOGLE_API_KEY?.trim() ||
        process.env.ANTHROPIC_API_KEY?.trim()
      );
  }

  return NextResponse.json({ 
    hasKey,
    provider: provider || null,
    model: null,
    supportsVision: null,
    visionWarning: hasKey ? null : "No LLM configured. Please configure your LLM API in settings to use template generation.",
  });
} 