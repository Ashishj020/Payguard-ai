import { useEffect, useRef, useState } from "react";
import { getWsUrl } from "../services/api";

export interface LiveEvent {
  event: string;
  data: any;
  receivedAt: string;
}

export function useLiveStream(onEvent?: (evt: LiveEvent) => void) {
  const [connected, setConnected] = useState(false);
  const [lastEvent, setLastEvent] = useState<LiveEvent | null>(null);
  const onEventRef = useRef(onEvent);
  onEventRef.current = onEvent;

  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let pingTimer: number | null = null;
    let unmounted = false;

    const connect = () => {
      if (unmounted) return;
      try {
        ws = new WebSocket(getWsUrl());
        ws.onopen = () => {
          if (unmounted) return;
          setConnected(true);
          pingTimer = window.setInterval(() => {
            if (ws?.readyState === WebSocket.OPEN) {
              ws.send("ping");
            }
          }, 25000);
        };
        ws.onmessage = (msg) => {
          try {
            const parsed = JSON.parse(msg.data);
            if (parsed.event === "pong") return;
            const evt: LiveEvent = {
              event: parsed.event,
              data: parsed.data,
              receivedAt: new Date().toISOString(),
            };
            setLastEvent(evt);
            onEventRef.current?.(evt);
          } catch {
            /* ignore malformed */
          }
        };
        ws.onclose = () => {
          if (pingTimer) window.clearInterval(pingTimer);
          setConnected(false);
          if (!unmounted) {
            reconnectTimer = window.setTimeout(connect, 3500);
          }
        };
        ws.onerror = () => {
          ws?.close();
        };
      } catch {
        setConnected(false);
        if (!unmounted) {
          reconnectTimer = window.setTimeout(connect, 4000);
        }
      }
    };

    connect();
    return () => {
      unmounted = true;
      if (pingTimer) window.clearInterval(pingTimer);
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  return { connected, lastEvent };
}
