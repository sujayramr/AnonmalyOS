// Layout.jsx
import React from "react";
import { Outlet, NavLink } from "react-router-dom";
import { motion } from "framer-motion";
import { Activity, History, Cpu } from "lucide-react";

const NAV = [
  { to: "/",        icon: Activity, label: "ANALYSE" },
  { to: "/history", icon: History,  label: "HISTORY"  },
];

export default function Layout() {
  return (
    <div className="flex h-screen overflow-hidden bg-bg">
      {/* Sidebar */}
      <aside className="w-16 flex flex-col items-center py-6 gap-6 border-r border-border bg-surface shrink-0">
        {/* Logo */}
        <div className="w-8 h-8 rounded border border-blue/40 flex items-center justify-center mb-4">
          <Cpu size={14} className="text-blue" />
        </div>

        {NAV.map(({ to, icon: Icon, label }) => (
          <NavLink key={to} to={to} end={to === "/"}>
            {({ isActive }) => (
              <motion.div
                whileHover={{ scale: 1.1 }}
                whileTap={{ scale: 0.95 }}
                title={label}
                className={`w-9 h-9 rounded flex items-center justify-center transition-colors cursor-pointer
                  ${isActive
                    ? "bg-blue/10 border border-blue/30 text-blue"
                    : "text-muted hover:text-dim border border-transparent"
                  }`}
              >
                <Icon size={15} />
              </motion.div>
            )}
          </NavLink>
        ))}
      </aside>

      {/* Main */}
      <main className="flex-1 overflow-y-auto">
        <Outlet />
      </main>
    </div>
  );
}
