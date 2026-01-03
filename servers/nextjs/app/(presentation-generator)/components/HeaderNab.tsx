"use client";
import { LayoutDashboard, Settings, Languages } from "lucide-react";
import React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { trackEvent, MixpanelEvent } from "@/utils/mixpanel";
import { RootState } from "@/store/store";
import { useSelector, useDispatch } from "react-redux";
import { toggleLanguage } from "@/store/slices/languageSlice";
import { useTranslation } from "@/lib/i18n";

const HeaderNav = () => {
  const dispatch = useDispatch();
  const canChangeKeys = useSelector((state: RootState) => state.userConfig.can_change_keys);
  const pathname = usePathname();
  const { t, language } = useTranslation();

  const handleToggleLanguage = () => {
    dispatch(toggleLanguage());
  };

  return (
    <div className="flex items-center gap-2">

      <Link
        href="/dashboard"
        prefetch={false}
        className="flex items-center gap-2 px-3 py-2 text-white hover:bg-primary/80 rounded-md transition-colors outline-none"
        role="menuitem"
        onClick={() => trackEvent(MixpanelEvent.Navigation, { from: pathname, to: "/dashboard" })}
      >
        <LayoutDashboard className="w-5 h-5" />
        <span className="text-sm font-medium font-inter">
          {t("dashboard")}
        </span>
      </Link>
      {canChangeKeys && (
        <Link
          href="/settings"
          prefetch={false}
          className="flex items-center gap-2 px-3 py-2 text-white hover:bg-primary/80 rounded-md transition-colors outline-none"
          role="menuitem"
          onClick={() => trackEvent(MixpanelEvent.Navigation, { from: pathname, to: "/settings" })}
        >
          <Settings className="w-5 h-5" />
          <span className="text-sm font-medium font-inter">
            {t("settings")}
          </span>
        </Link>
      )}
      <button
        onClick={handleToggleLanguage}
        className="flex items-center gap-2 px-3 py-2 text-white hover:bg-primary/80 rounded-md transition-colors outline-none"
        role="menuitem"
        aria-label={t("switchLanguage")}
        title={t("switchLanguage")}
      >
        <Languages className="w-5 h-5" />
        <span className="text-sm font-medium font-inter">
          {language === "en" ? "中文" : "EN"}
        </span>
      </button>
    </div>
  );
};

export default HeaderNav;
