import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, apiFetch, errorMessage, type Connection } from "./api";

export type Resource<T> = {
  data: T | null;
  loading: boolean;
  error: string | null;
  status: number | null;
  refresh: () => void;
};

export function useApi<T>(conn: Connection, path: string | null): Resource<T> {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState<boolean>(Boolean(path));
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<number | null>(null);
  const [nonce, setNonce] = useState(0);
  const refresh = useCallback(() => setNonce((n) => n + 1), []);

  useEffect(() => {
    if (!path) {
      setLoading(false);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    apiFetch<T>(conn, path, { signal: controller.signal })
      .then((result) => {
        setData(result);
        setStatus(200);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(errorMessage(err));
        setStatus(err instanceof ApiError ? err.status : null);
        setLoading(false);
      });
    return () => controller.abort();
  }, [conn, path, nonce]);

  return { data, loading, error, status, refresh };
}

export type MutationState = {
  busy: boolean;
  error: string | null;
  message: string | null;
  clear: () => void;
};

export function useAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const run = useCallback(async <T,>(fn: () => Promise<T>, successMessage?: string): Promise<T | null> => {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const result = await fn();
      if (mounted.current) {
        if (successMessage) setMessage(successMessage);
        setBusy(false);
      }
      return result;
    } catch (err) {
      if (mounted.current) {
        setError(errorMessage(err));
        setBusy(false);
      }
      return null;
    }
  }, []);

  const clear = useCallback(() => {
    setError(null);
    setMessage(null);
  }, []);

  return { busy, error, message, run, clear };
}
