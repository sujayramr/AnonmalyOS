// DropZone.jsx
import React, { useState, useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { motion, AnimatePresence } from "framer-motion";
import { UploadCloud, FileText, X } from "lucide-react";

export default function DropZone({ onFileSelect, file, onClear }) {
  const [dragOver, setDragOver] = useState(false);

  const onDrop = useCallback((accepted) => {
    if (accepted[0]) onFileSelect(accepted[0]);
    setDragOver(false);
  }, [onFileSelect]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept:   { "text/plain": [".log",".txt"] },
    multiple: false,
    onDragEnter: () => setDragOver(true),
    onDragLeave: () => setDragOver(false),
  });

  return (
    <AnimatePresence mode="wait">
      {file ? (
        <motion.div
          key="file"
          initial={{ opacity: 0, scale: 0.97 }}
          animate={{ opacity: 1, scale: 1 }}
          exit={{ opacity: 0, scale: 0.97 }}
          className="border border-green/30 bg-green/5 rounded-lg p-4 flex items-center justify-between"
        >
          <div className="flex items-center gap-3">
            <FileText size={16} className="text-green" />
            <div>
              <p className="font-mono text-[12px] text-text">{file.name}</p>
              <p className="font-mono text-[10px] text-muted">
                {(file.size / 1024).toFixed(1)} KB
              </p>
            </div>
          </div>
          <button
            onClick={onClear}
            className="text-muted hover:text-red transition-colors"
          >
            <X size={14} />
          </button>
        </motion.div>
      ) : (
        <motion.div
          key="drop"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          {...getRootProps()}
          className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-all
            ${isDragActive || dragOver
              ? "border-blue/50 bg-blue/5"
              : "border-border hover:border-muted"
            }`}
        >
          <input {...getInputProps()} />
          <motion.div
            animate={{ y: isDragActive ? -4 : 0 }}
            transition={{ type: "spring", stiffness: 300 }}
            className="flex flex-col items-center gap-2"
          >
            <UploadCloud
              size={28}
              className={isDragActive ? "text-blue" : "text-muted"}
            />
            <p className="font-mono text-[11px] text-muted tracking-wider">
              {isDragActive
                ? "DROP TO UPLOAD"
                : "DRAG & DROP LOG FILE OR CLICK TO BROWSE"
              }
            </p>
            <p className="text-[10px] text-muted/60">.log · .txt · max 200 MB</p>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
