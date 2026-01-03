import { createSlice, PayloadAction } from "@reduxjs/toolkit";

export type Language = "en" | "zh";

interface LanguageState {
  language: Language;
}

const getInitialLanguage = (): Language => {
  if (typeof window !== "undefined") {
    const saved = localStorage.getItem("app_language");
    if (saved === "en" || saved === "zh") {
      return saved;
    }
  }
  return "en";
};

const initialState: LanguageState = {
  language: "en",
};

const languageSlice = createSlice({
  name: "language",
  initialState,
  reducers: {
    setLanguage: (state, action: PayloadAction<Language>) => {
      state.language = action.payload;
      if (typeof window !== "undefined") {
        localStorage.setItem("app_language", action.payload);
      }
    },
    toggleLanguage: (state) => {
      state.language = state.language === "en" ? "zh" : "en";
      if (typeof window !== "undefined") {
        localStorage.setItem("app_language", state.language);
      }
    },
    initLanguage: (state) => {
      state.language = getInitialLanguage();
    },
  },
});

export const { setLanguage, toggleLanguage, initLanguage } = languageSlice.actions;
export default languageSlice.reducer;
