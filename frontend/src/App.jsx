import React, { useEffect, useState } from "react";
import { Menu, Stethoscope, X } from "lucide-react";
import { getHealth } from "./api";
import HomePage from "./pages/HomePage";
import ChatVoicePage from "./pages/ChatVoicePage";
import SkinDetectionPage from "./pages/SkinDetectionPage";
import ModelInfoPage from "./pages/ModelInfoPage";
import AboutPage from "./pages/AboutPage";
import PrivacyPage from "./pages/PrivacyPage";

const NAV_ITEMS = [
  { id: "home", path: "/", label: "Home" },
  { id: "skin", path: "/skin", label: "Skin Detection" },
  { id: "chat", path: "/chat", label: "Chat & Voice" },
  { id: "model", path: "/model", label: "Model Info" },
  { id: "about", path: "/about", label: "About" },
  { id: "privacy", path: "/privacy", label: "Privacy & Disclaimer" },
];

function pageFromPath(pathname) {
  const clean = (pathname || "/").replace(/\/+$/, "") || "/";
  const match = NAV_ITEMS.find((item) => item.path === clean);
  return match ? match.id : "home";
}

export default function App() {
  const [page, setPage] = useState(() => pageFromPath(window.location.pathname));
  const [menuOpen, setMenuOpen] = useState(false);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));

    const onPopState = () => setPage(pageFromPath(window.location.pathname));
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  function navigate(id) {
    const target = NAV_ITEMS.find((item) => item.id === id) || NAV_ITEMS[0];
    if (window.location.pathname !== target.path) {
      window.history.pushState({}, "", target.path);
    }
    setPage(target.id);
    setMenuOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3 sm:px-6">
          <button
            type="button"
            onClick={() => navigate("home")}
            className="flex items-center gap-2.5 text-left"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-navy-900 text-cyan-400">
              <Stethoscope className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-bold leading-tight text-navy-900">DocAppa</div>
              <div className="text-[11px] font-medium text-slate-500">AI Doctor Assistant</div>
            </div>
          </button>

          {/* Desktop Nav */}
          <nav className="hidden items-center gap-1 md:flex">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => navigate(item.id)}
                className={`rounded-lg px-3 py-2 text-xs font-semibold transition ${
                  page === item.id
                    ? "bg-navy-900 text-white"
                    : "text-slate-600 hover:bg-slate-100 hover:text-navy-900"
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          {/* Mobile Menu Toggle */}
          <button
            type="button"
            onClick={() => setMenuOpen((o) => !o)}
            className="rounded-lg p-2 text-slate-700 hover:bg-slate-100 md:hidden"
            aria-label="Toggle navigation"
          >
            {menuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>

        {/* Mobile Drawer */}
        {menuOpen && (
          <nav className="border-t border-slate-200 bg-white px-4 py-3 md:hidden">
            <div className="flex flex-col gap-1">
              {NAV_ITEMS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => navigate(item.id)}
                  className={`rounded-lg px-3 py-2.5 text-left text-sm font-semibold ${
                    page === item.id
                      ? "bg-navy-900 text-white"
                      : "text-slate-700 hover:bg-slate-100"
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </nav>
        )}
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6">
        {page === "home" && <HomePage onNavigate={navigate} health={health} />}
        {page === "skin" && <SkinDetectionPage />}
        {page === "chat" && <ChatVoicePage />}
        {page === "model" && <ModelInfoPage />}
        {page === "about" && <AboutPage />}
        {page === "privacy" && <PrivacyPage />}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-5 text-center text-xs text-slate-500">
        <div className="mx-auto max-w-6xl px-4">
          DocAppa — AI Doctor Assistant • Educational research prototype only — NOT a clinically
          validated diagnosis. Consult a dermatologist. •{" "}
          <button
            type="button"
            onClick={() => navigate("privacy")}
            className="font-semibold text-sky-700 hover:underline"
          >
            Privacy &amp; Disclaimer
          </button>
        </div>
      </footer>
    </div>
  );
}
