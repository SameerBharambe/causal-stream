import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, errorMessage, opsFetch, type OpsConnection } from "./api";

export type Resource<T> = {
  data: T | null;
  loading: boolean;
  error: string | null;
  status: number | null;
  refresh: () => void;
};

export function useOpsApi<T>(conn: OpsConnection, path: string | null, pollMs?: number): Resource<T> {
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
    let timer: number | undefined;
    let active = true;
    async function load(showLoading: boolean) {
      if (showLoading) setLoading(true);
      try {
        const result = await opsFetch<T>(conn, path as string, { signal: controller.signal });
        if (!active) return;
        setData(result);
        setStatus(200);
        setError(null);
        setLoading(false);
      } catch (err) {
        if (!active || (err instanceof DOMException && err.name === "AbortError")) return;
        setError(errorMessage(err));
        setStatus(err instanceof ApiError ? err.status : null);
        setLoading(false);
      }
    }
    load(true);
    if (pollMs && pollMs > 0) {
      timer = window.setInterval(() => load(false), pollMs);
    }
    return () => {
      active = false;
      controller.abort();
      if (timer) window.clearInterval(timer);
    };
  }, [conn, path, nonce, pollMs]);

  return { data, loading, error, status, refresh };
}

export function useOpsAction() {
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

  return { busy, error, message, run };
}
