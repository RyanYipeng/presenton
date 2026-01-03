import React from "react";
import Header from "@/app/(presentation-generator)/dashboard/components/Header";

interface APIKeyWarningProps {
  visionWarning?: string | null;
}

export const APIKeyWarning: React.FC<APIKeyWarningProps> = ({ visionWarning }) => {
  return (
    <div className="min-h-screen font-roboto bg-gradient-to-br from-slate-50 to-slate-100">
      <Header />
      <div className="flex items-center justify-center aspect-video mx-auto px-6">
        <div className="text-center space-y-4 my-6 bg-white p-10 rounded-lg shadow-lg max-w-2xl">
          <h1 className="text-xl font-bold text-gray-900">
            LLM Configuration Required
          </h1>
          <p className="text-lg text-gray-600">
            {visionWarning || "Please configure your LLM API to enable template creation."}
          </p>
          <div className="text-sm text-gray-500 space-y-2 text-left bg-gray-50 p-4 rounded-lg">
            <p className="font-medium">Supported LLM providers:</p>
            <ul className="list-disc list-inside space-y-1">
              <li><strong>OpenAI</strong> - GPT-4o, GPT-4-turbo (vision supported)</li>
              <li><strong>Google</strong> - Gemini 2.0 Flash, Gemini 1.5 Pro (vision supported)</li>
              <li><strong>Anthropic</strong> - Claude 3.5 Sonnet, Claude 3 Opus (vision supported)</li>
              <li><strong>Ollama</strong> - LLaVA, Moondream (local, vision supported)</li>
              <li><strong>Custom</strong> - Any OpenAI-compatible API</li>
            </ul>
          </div>
          <p className="text-sm text-gray-500">
            Configure your API key in settings or via environment variables (LLM, OPENAI_API_KEY, GOOGLE_API_KEY, etc.)
          </p>
        </div>
      </div>
    </div>
  );
}; 