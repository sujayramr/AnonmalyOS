// App.jsx
import React from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import Layout from "./components/ui/Layout";
import Dashboard from "./components/pages/Dashboard";
import History from "./components/pages/History";

export default function App() {
  return (
    <BrowserRouter>
      <div className="scanlines">
        <Routes>
          <Route path="/" element={<Layout />}>
            <Route index element={<Dashboard />} />
            <Route path="history" element={<History />} />
          </Route>
        </Routes>
      </div>
    </BrowserRouter>
  );
}
