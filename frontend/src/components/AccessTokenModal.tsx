import React, { useEffect, useState } from "react";
import { KeyRound, Trash2, X } from "lucide-react";

interface AccessTokenModalProps {
  open: boolean;
  currentToken: string | null;
  onClose: () => void;
  onSave: (token: string) => void;
  onClear: () => void;
}

export function AccessTokenModal({
  open,
  currentToken,
  onClose,
  onSave,
  onClear,
}: AccessTokenModalProps) {
  const [value, setValue] = useState(currentToken ?? "");

  useEffect(() => {
    if (open) {
      setValue(currentToken ?? "");
    }
  }, [open, currentToken]);

  if (!open) return null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = value.trim();
    if (!trimmed) return;
    onSave(trimmed);
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/40 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="access-token-dialog-title"
    >
      <div className="w-full max-w-md rounded-lg border border-zinc-200 bg-white shadow-lg">
        <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-indigo-600" />
            <h2
              id="access-token-dialog-title"
              className="text-sm font-semibold text-zinc-900"
            >
              API Access Token
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700"
            aria-label="Close access token dialog"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 p-5">
          <p className="text-xs leading-relaxed text-zinc-600">
            Dashboard exploration and <span className="font-medium text-zinc-800">Offline Demo Mode</span>{" "}
            are open to all visitors. Enter an access token to unlock{" "}
            <span className="font-medium text-zinc-800">Live Gemini</span> QA runs.
            The token is stored only in this browser&apos;s local storage and sent as a
            Bearer header.
          </p>

          <div>
            <label
              htmlFor="api-access-token-input"
              className="mb-1.5 block text-xs font-medium text-zinc-700"
            >
              Access Token
            </label>
            <input
              id="api-access-token-input"
              type="password"
              value={value}
              onChange={(e) => setValue(e.target.value)}
              placeholder="Paste API_AUTH_TOKEN"
              autoComplete="off"
              className="w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            />
          </div>

          <div className="flex items-center justify-between pt-1">
            {currentToken ? (
              <button
                type="button"
                onClick={() => {
                  onClear();
                  setValue("");
                  onClose();
                }}
                className="inline-flex items-center gap-1.5 rounded-md border border-zinc-200 px-3 py-1.5 text-xs font-medium text-rose-600 hover:bg-rose-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear Token
              </button>
            ) : (
              <span className="text-xs text-zinc-400">No token stored</span>
            )}

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClose}
                className="rounded-md border border-zinc-200 px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={!value.trim()}
                className="rounded-md bg-indigo-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Save Token
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
