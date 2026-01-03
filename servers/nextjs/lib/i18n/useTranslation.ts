import { useSelector } from "react-redux";
import { RootState } from "@/store/store";
import { translations, TranslationKey } from "./translations";

export function useTranslation() {
  const language = useSelector((state: RootState) => state.language.language);
  
  const t = (key: TranslationKey): string => {
    return translations[language][key] || translations.en[key] || key;
  };
  
  return { t, language };
}
