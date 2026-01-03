import { useState, useEffect } from "react";

interface LLMConfig {
  hasRequiredKey: boolean;
  provider: string | null;
  model: string | null;
  supportsVision: boolean | null;
  visionWarning: string | null;
}

export const useAPIKeyCheck = () => {
  const [config, setConfig] = useState<LLMConfig>({
    hasRequiredKey: false,
    provider: null,
    model: null,
    supportsVision: null,
    visionWarning: null,
  });
  const [isRequiredKeyLoading, setIsRequiredKeyLoading] = useState(true);

  useEffect(() => {
    fetch("/api/has-required-key")
      .then((res) => res.json())
      .then((data) => {
        setConfig({
          hasRequiredKey: Boolean(data.hasKey),
          provider: data.provider || null,
          model: data.model || null,
          supportsVision: data.supportsVision ?? null,
          visionWarning: data.visionWarning || null,
        });
        setIsRequiredKeyLoading(false);
      })
      .catch(() => {
        setConfig({
          hasRequiredKey: false,
          provider: null,
          model: null,
          supportsVision: null,
          visionWarning: "Failed to check LLM configuration",
        });
        setIsRequiredKeyLoading(false);
      });
  }, []);

  return { 
    hasRequiredKey: config.hasRequiredKey, 
    isRequiredKeyLoading,
    provider: config.provider,
    model: config.model,
    supportsVision: config.supportsVision,
    visionWarning: config.visionWarning,
  };
}; 