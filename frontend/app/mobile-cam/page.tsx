'use client';

import React, { Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import { Camera, CheckCircle2, FlipHorizontal, Radio, RefreshCw, ShieldAlert, Wifi } from 'lucide-react';

function MobileCameraStreamerInner() {
  const searchParams = useSearchParams();
  const sessionId = searchParams.get('session') || 'default';

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const pcRef = useRef<RTCPeerConnection | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const frameLoopRef = useRef<number | null>(null);

  const [facingMode, setFacingMode] = useState<'user' | 'environment'>('user');
  const [wsConnected, setWsConnected] = useState(false);
  const [desktopReady, setDesktopReady] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [resolutionText, setResolutionText] = useState('1080p HD');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const desktopWebRtcReadyRef = useRef<boolean>(false);

  const startWebRtcNegotiation = useCallback(async (stream: MediaStream, ws: WebSocket) => {
    try {
      pcRef.current?.close();
      const pc = new RTCPeerConnection({
        iceServers: [{ urls: 'stun:stun.l.google.com:19302' }],
      });
      pcRef.current = pc;

      stream.getVideoTracks().forEach((track) => pc.addTrack(track, stream));

      pc.onicecandidate = (e) => {
        if (e.candidate && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'ice-candidate', candidate: e.candidate }));
        }
      };

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'offer', sdp: pc.localDescription }));
      }
    } catch {}
  }, []);

  const startMobileCamera = useCallback(
    async (targetFacing: 'user' | 'environment') => {
      setErrorMsg(null);
      try {
        if (streamRef.current) {
          streamRef.current.getTracks().forEach((t) => t.stop());
        }

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          setErrorMsg(
            'Brauzer HTTP tarmoqda getUserMedia ruxsatini chekladi — pastdagi HD Video tugmasi orqali yoki HTTPS/Chrome flag bilan ulang.'
          );
          return;
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: targetFacing },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        });

        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          const vw = videoRef.current.videoWidth || 1920;
          const vh = videoRef.current.videoHeight || 1080;
          setResolutionText(`${vw}×${vh}`);
          if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(
              JSON.stringify({
                type: 'camera_meta',
                width: vw,
                height: vh,
                facingMode: targetFacing,
              })
            );
            startWebRtcNegotiation(stream, wsRef.current);
          }
        }
        setStreaming(true);
      } catch (err: any) {
        setErrorMsg(err?.message || 'Kamera ruxsati berilmadi.');
      }
    },
    [startWebRtcNegotiation]
  );

  // Connect WebSocket signaling & binary 24-FPS HD JPEG frame relay
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const host = window.location.hostname || 'localhost';
    const wsProto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(
      `${wsProto}://${host}:8000/ws/camera/${encodeURIComponent(sessionId)}?role=mobile`
    );
    ws.binaryType = 'arraybuffer';
    wsRef.current = ws;

    ws.onopen = () => {
      setWsConnected(true);
      if (streamRef.current) {
        startWebRtcNegotiation(streamRef.current, ws);
      }
    };

    ws.onclose = () => {
      setWsConnected(false);
    };

    ws.onmessage = async (ev) => {
      if (typeof ev.data !== 'string') return;
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'peer_status') {
          const isDesk = Boolean(msg.desktopConnected);
          setDesktopReady(isDesk);
          if (!isDesk) {
            desktopWebRtcReadyRef.current = false;
          } else if (streamRef.current && ws.readyState === WebSocket.OPEN) {
            desktopWebRtcReadyRef.current = false;
            startWebRtcNegotiation(streamRef.current, ws);
          }
        } else if (msg.type === 'webrtc_track_ready') {
          desktopWebRtcReadyRef.current = true;
        } else if (msg.type === 'answer' && msg.sdp && pcRef.current) {
          await pcRef.current.setRemoteDescription(new RTCSessionDescription(msg.sdp));
        } else if (msg.type === 'ice-candidate' && msg.candidate && pcRef.current) {
          await pcRef.current.addIceCandidate(new RTCIceCandidate(msg.candidate));
        } else if (msg.type === 'switch_lens') {
          setFacingMode((prev) => {
            const next = prev === 'user' ? 'environment' : 'user';
            startMobileCamera(next);
            return next;
          });
        }
      } catch {}
    };

    return () => {
      ws.close();
      pcRef.current?.close();
    };
  }, [sessionId, startMobileCamera, startWebRtcNegotiation]);

  // Auto-start camera on page open
  useEffect(() => {
    startMobileCamera(facingMode);
    return () => {
      if (frameLoopRef.current) window.clearInterval(frameLoopRef.current);
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Continuous 24-FPS Binary JPEG Relay (instant zero-firewall fallback alongside WebRTC!)
  useEffect(() => {
    if (!streaming) return;
    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement('canvas');
    }

    let encoding = false;
    const id = window.setInterval(() => {
      const ws = wsRef.current;
      const video = videoRef.current;
      const canvas = captureCanvasRef.current;
      if (
        encoding ||
        !ws ||
        ws.readyState !== WebSocket.OPEN ||
        ws.bufferedAmount > 256_000 ||
        !video ||
        video.videoWidth === 0 ||
        !canvas
      ) {
        return;
      }

      // Only pause WS binary JPEG relay once desktop confirms live WebRTC video track receipt!
      if (
        desktopWebRtcReadyRef.current &&
        (pcRef.current?.iceConnectionState === 'connected' ||
          pcRef.current?.iceConnectionState === 'completed')
      ) {
        return;
      }

      const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
      const tw = Math.round(video.videoWidth * scale);
      const th = Math.round(video.videoHeight * scale);
      if (canvas.width !== tw || canvas.height !== th) {
        canvas.width = tw;
        canvas.height = th;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(video, 0, 0, tw, th);

      encoding = true;
      canvas.toBlob(
        (blob) => {
          if (blob && ws.readyState === WebSocket.OPEN) {
            blob
              .arrayBuffer()
              .then((buf) => ws.send(buf))
              .catch(() => {})
              .finally(() => {
                encoding = false;
              });
          } else {
            encoding = false;
          }
        },
        'image/jpeg',
        0.78
      );
    }, 42);

    frameLoopRef.current = id;
    return () => window.clearInterval(id);
  }, [streaming]);

  // Fallback video file/capture streamer if mobile HTTP blocks getUserMedia
  const handleFallbackVideoInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !videoRef.current) return;
    const url = URL.createObjectURL(file);
    videoRef.current.srcObject = null;
    videoRef.current.src = url;
    videoRef.current.loop = true;
    videoRef.current
      .play()
      .then(() => {
        setErrorMsg(null);
        setStreaming(true);
      })
      .catch(() => {});
  };

  return (
    <div className="flex min-h-screen flex-col justify-between bg-slate-950 p-4 text-slate-100">
      <div className="flex items-center justify-between rounded-2xl border border-slate-800 bg-slate-900/90 px-4 py-3">
        <div className="flex items-center gap-2">
          <Radio className={`h-4 w-4 ${wsConnected ? 'animate-pulse text-emerald-400' : 'text-amber-400'}`} />
          <div>
            <div className="text-xs font-extrabold">NeuroPain AI • HD Mobile Cam</div>
            <div className="font-mono text-[10px] text-cyan-300">
              Session: {sessionId} • {resolutionText}
            </div>
          </div>
        </div>
        <span
          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[10px] font-extrabold ${
            wsConnected
              ? 'bg-emerald-500/20 text-emerald-300'
              : 'bg-amber-500/20 text-amber-300'
          }`}
        >
          {wsConnected ? <CheckCircle2 className="h-3 w-3" /> : <Wifi className="h-3 w-3" />}
          {wsConnected ? (desktopReady ? 'Kompyuter ulandi' : 'Server ulandi') : 'Ulanmoqda...'}
        </span>
      </div>

      <div className="relative my-3 flex flex-1 items-center justify-center overflow-hidden rounded-2xl border border-slate-800 bg-black">
        <video
          ref={videoRef}
          playsInline
          muted
          className={`h-full max-h-[72vh] w-full object-cover ${
            facingMode === 'user' ? '-scale-x-100' : ''
          }`}
        />

        {errorMsg && (
          <div className="absolute inset-x-4 rounded-2xl border border-amber-500/50 bg-slate-950/95 p-4 text-center">
            <ShieldAlert className="mx-auto mb-2 h-7 w-7 text-amber-400" />
            <p className="text-xs font-bold text-amber-200">{errorMsg}</p>
            <div className="mt-3 flex flex-col items-center gap-2">
              {typeof window !== 'undefined' && window.location.protocol === 'http:' && (
                <a
                  href={`https://${window.location.hostname}:8443/mobile-cam?session=${encodeURIComponent(
                    sessionId
                  )}`}
                  className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-[#0284C7] to-[#0D9488] px-4 py-2.5 text-xs font-extrabold text-white shadow"
                >
                  <Wifi className="h-4 w-4" />
                  <span>HTTPS Jonli Kameraga O‘tish (:8443)</span>
                </a>
              )}
              <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-cyan-500/45 bg-slate-900 px-4 py-2 text-xs font-extrabold text-cyan-300 shadow">
                <Camera className="h-4 w-4" />
                <span>HD Kamerani ochish (Fallback)</span>
                <input
                  type="file"
                  accept="video/*"
                  capture="user"
                  onChange={handleFallbackVideoInput}
                  className="hidden"
                />
              </label>
            </div>
          </div>
        )}
      </div>

      <div className="grid grid-cols-2 gap-2.5">
        <button
          type="button"
          onClick={() => {
            const next = facingMode === 'user' ? 'environment' : 'user';
            setFacingMode(next);
            startMobileCamera(next);
          }}
          className="flex items-center justify-center gap-2 rounded-xl border border-cyan-500/40 bg-slate-900 py-3 text-xs font-extrabold text-cyan-300 active:scale-95"
        >
          <FlipHorizontal className="h-4 w-4" />
          <span>{facingMode === 'user' ? 'Orqa kamera (1080p)' : 'Old kamera (Selfie)'}</span>
        </button>

        <button
          type="button"
          onClick={() => startMobileCamera(facingMode)}
          className="flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#0284C7] to-[#0D9488] py-3 text-xs font-extrabold text-white shadow active:scale-95"
        >
          <RefreshCw className="h-4 w-4" />
          <span>Kamerani yangilash</span>
        </button>
      </div>
    </div>
  );
}

export default function MobileCamPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-screen items-center justify-center bg-slate-950 text-xs font-bold text-cyan-300">
          HD Kamera yuklanmoqda...
        </div>
      }
    >
      <MobileCameraStreamerInner />
    </Suspense>
  );
}
