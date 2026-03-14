/**
 * OpenAI Response Sanitization Proxy
 *
 * HTTP proxy that intercepts OpenAI-compatible API responses from CLIProxy
 * to fix malformed responses that crash AI SDK clients (e.g., opencode).
 *
 * Fixes:
 * 1. Ensures chat completion response `id` field is always a string
 * 2. Ensures tool_call `id` fields are always strings
 * 3. Handles mid-stream errors gracefully (context canceled, etc.)
 * 4. Ensures streaming chunks have valid `id` fields
 *
 * Follows ToolSanitizationProxy/CodexReasoningProxy pattern.
 */

import * as http from 'http';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { URL } from 'url';
import { getCcsDir } from '../utils/config-manager';

const STATE_FILE = 'openai-response-proxy.json';

function getStateFilePath(): string {
  return path.join(getCcsDir(), 'cliproxy', STATE_FILE);
}

export function writeProxyState(port: number): void {
  const filePath = getStateFilePath();
  const dir = path.dirname(filePath);
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  }
  fs.writeFileSync(filePath, JSON.stringify({ port, pid: process.pid }), 'utf-8');
}

export function clearProxyState(): void {
  try {
    fs.unlinkSync(getStateFilePath());
  } catch {
    // noop
  }
}

export function readProxyState(): { port: number; pid: number } | null {
  try {
    const raw = fs.readFileSync(getStateFilePath(), 'utf-8');
    const state = JSON.parse(raw) as { port?: number; pid?: number };
    if (typeof state.port !== 'number' || typeof state.pid !== 'number') return null;

    // Verify the process is still alive
    try {
      process.kill(state.pid, 0);
    } catch {
      clearProxyState();
      return null;
    }
    return { port: state.port, pid: state.pid };
  } catch {
    return null;
  }
}

export interface OpenAIResponseSanitizationProxyConfig {
  /** Upstream CLIProxy URL (e.g., http://127.0.0.1:8317) */
  upstreamBaseUrl: string;
  /** Enable verbose logging */
  verbose?: boolean;
  /** Request timeout in milliseconds */
  timeoutMs?: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Generate a unique ID for chat completion responses */
function generateChatCompletionId(): string {
  const hex = Math.random().toString(16).slice(2, 10);
  return `chatcmpl-ccs-${hex}`;
}

/** Generate a unique ID for tool calls */
function generateToolCallId(): string {
  const hex = Math.random().toString(16).slice(2, 10);
  return `call_ccs_${hex}`;
}

/**
 * Sanitize a buffered (non-streaming) OpenAI chat completion response.
 * Ensures `id` is a string and all tool_call entries have string `id` fields.
 */
function sanitizeBufferedResponse(data: Record<string, unknown>): {
  data: Record<string, unknown>;
  fixes: string[];
} {
  const fixes: string[] = [];

  // Fix top-level `id` field
  if (typeof data.id !== 'string' || !data.id) {
    const newId = generateChatCompletionId();
    fixes.push(`response.id: ${JSON.stringify(data.id)} → "${newId}"`);
    data.id = newId;
  }

  // Fix choices[].message.tool_calls[].id
  if (Array.isArray(data.choices)) {
    for (let ci = 0; ci < data.choices.length; ci++) {
      const choice = data.choices[ci];
      if (!isRecord(choice)) continue;

      const message = choice.message;
      if (!isRecord(message)) continue;

      if (Array.isArray(message.tool_calls)) {
        for (let ti = 0; ti < message.tool_calls.length; ti++) {
          const tc = message.tool_calls[ti];
          if (!isRecord(tc)) continue;

          if (typeof tc.id !== 'string' || !tc.id) {
            const newId = generateToolCallId();
            fixes.push(
              `choices[${ci}].message.tool_calls[${ti}].id: ${JSON.stringify(tc.id)} → "${newId}"`
            );
            tc.id = newId;
          }
        }
      }
    }
  }

  return { data, fixes };
}

/**
 * Sanitize a single SSE chunk (streaming chat completion delta).
 * Ensures `id` is a string and tool_call deltas have string `id` fields.
 */
function sanitizeStreamingChunk(data: Record<string, unknown>): {
  data: Record<string, unknown>;
  fixes: string[];
} {
  const fixes: string[] = [];

  // Fix top-level `id` field on every chunk
  if (typeof data.id !== 'string' || !data.id) {
    const newId = generateChatCompletionId();
    fixes.push(`chunk.id: ${JSON.stringify(data.id)} → "${newId}"`);
    data.id = newId;
  }

  // Fix choices[].delta.tool_calls[].id
  if (Array.isArray(data.choices)) {
    for (let ci = 0; ci < data.choices.length; ci++) {
      const choice = data.choices[ci];
      if (!isRecord(choice)) continue;

      const delta = choice.delta;
      if (!isRecord(delta)) continue;

      if (Array.isArray(delta.tool_calls)) {
        for (let ti = 0; ti < delta.tool_calls.length; ti++) {
          const tc = delta.tool_calls[ti];
          if (!isRecord(tc)) continue;

          // Only fix `id` if it exists but is not a string.
          // In streaming, `id` is only present on the first delta for each tool_call.
          if ('id' in tc && (typeof tc.id !== 'string' || !tc.id)) {
            const newId = generateToolCallId();
            fixes.push(
              `chunk.choices[${ci}].delta.tool_calls[${ti}].id: ${JSON.stringify(tc.id)} → "${newId}"`
            );
            tc.id = newId;
          }
        }
      }
    }
  }

  return { data, fixes };
}

/**
 * Check if a parsed JSON object is an error response (not a valid chat completion).
 * CLIProxy sometimes sends error objects mid-stream that crash AI SDK parsers.
 */
function isErrorResponse(data: unknown): boolean {
  if (!isRecord(data)) return false;
  return (
    isRecord(data.error) && typeof (data.error as Record<string, unknown>).message === 'string'
  );
}

/**
 * Convert an error response into a valid OpenAI streaming error chunk
 * that AI SDK can handle gracefully.
 */
function buildStreamingErrorChunk(errorData: Record<string, unknown>): string {
  const errorObj = errorData.error as Record<string, unknown>;
  const message = (errorObj.message as string) || 'Unknown upstream error';

  // Send a valid chat completion chunk with the error as content,
  // then send [DONE] to properly terminate the stream.
  const chunk = {
    id: generateChatCompletionId(),
    object: 'chat.completion.chunk',
    created: Math.floor(Date.now() / 1000),
    model: 'unknown',
    choices: [
      {
        index: 0,
        delta: {
          content: `[Proxy Error] ${message}`,
        },
        finish_reason: 'stop',
      },
    ],
  };

  return `data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`;
}

export class OpenAIResponseSanitizationProxy {
  private server: http.Server | null = null;
  private port: number | null = null;
  private readonly config: Required<OpenAIResponseSanitizationProxyConfig>;
  private readonly logFilePath: string;
  private readonly debugMode: boolean;

  constructor(config: OpenAIResponseSanitizationProxyConfig) {
    this.config = {
      upstreamBaseUrl: config.upstreamBaseUrl,
      verbose: config.verbose ?? false,
      timeoutMs: config.timeoutMs ?? 120000,
    };
    this.debugMode = process.env.CCS_DEBUG === '1';
    this.logFilePath = this.initLogFile();
  }

  private initLogFile(): string {
    const logsDir = path.join(getCcsDir(), 'logs');
    try {
      if (!fs.existsSync(logsDir)) {
        fs.mkdirSync(logsDir, { recursive: true });
      }
    } catch {
      return path.join(os.tmpdir(), 'openai-response-sanitization-proxy.log');
    }
    return path.join(logsDir, 'openai-response-sanitization-proxy.log');
  }

  private writeLog(level: 'info' | 'warn' | 'error', message: string): void {
    const timestamp = new Date().toISOString();
    const prefix = level === 'info' ? '[i]' : level === 'warn' ? '[!]' : '[X]';
    const logLine = `${timestamp} ${prefix} ${message}\n`;

    try {
      fs.appendFileSync(this.logFilePath, logLine);
    } catch {
      // Silently ignore file write errors
    }

    if (this.debugMode) {
      console.error(`${prefix} ${message}`);
    }
  }

  private log(message: string): void {
    if (this.config.verbose) {
      this.writeLog('info', `[openai-response-proxy] ${message}`);
    }
  }

  /**
   * Start the proxy server on an ephemeral port.
   * @returns The assigned port number
   */
  async start(): Promise<number> {
    if (this.server) return this.port ?? 0;

    return new Promise((resolve, reject) => {
      this.server = http.createServer((req, res) => {
        void this.handleRequest(req, res);
      });

      this.server.listen(0, '127.0.0.1', () => {
        const address = this.server?.address();
        this.port = typeof address === 'object' && address ? address.port : 0;
        this.writeLog('info', `OpenAI response sanitization proxy active (port ${this.port})`);
        resolve(this.port);
      });

      this.server.on('error', (err) => reject(err));
    });
  }

  /**
   * Stop the proxy server.
   */
  stop(): void {
    if (!this.server) return;
    this.server.close();
    this.server = null;
    this.port = null;
  }

  /**
   * Get the port the proxy is listening on.
   */
  getPort(): number | null {
    return this.port;
  }

  private readBody(req: http.IncomingMessage): Promise<string> {
    return new Promise((resolve, reject) => {
      const chunks: Buffer[] = [];
      const maxSize = 10 * 1024 * 1024; // 10MB
      let total = 0;

      req.on('data', (chunk: Buffer) => {
        total += chunk.length;
        if (total > maxSize) {
          req.destroy();
          reject(new Error('Request body too large (max 10MB)'));
          return;
        }
        chunks.push(chunk);
      });

      req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
      req.on('error', reject);
    });
  }

  private buildForwardHeaders(
    originalHeaders: http.IncomingHttpHeaders,
    bodyString?: string
  ): http.OutgoingHttpHeaders {
    const headers: http.OutgoingHttpHeaders = {};

    const hopByHop = new Set([
      'host',
      'content-length',
      'connection',
      'transfer-encoding',
      'keep-alive',
      'proxy-authenticate',
      'proxy-authorization',
      'te',
      'trailer',
      'upgrade',
    ]);

    for (const [key, value] of Object.entries(originalHeaders)) {
      if (!value) continue;
      const lower = key.toLowerCase();
      if (hopByHop.has(lower)) continue;
      headers[key] = value;
    }

    if (bodyString !== undefined) {
      headers['Content-Type'] = headers['Content-Type'] || 'application/json';
      headers['Content-Length'] = Buffer.byteLength(bodyString);
    }

    return headers;
  }

  private async handleRequest(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
    const method = req.method || 'GET';
    const requestPath = req.url || '/';
    const upstreamBase = new URL(this.config.upstreamBaseUrl);
    const fullUpstreamUrl = new URL(requestPath, upstreamBase);

    this.log(`${method} ${requestPath} → ${fullUpstreamUrl.href}`);

    const contentType = String(req.headers['content-type'] || '');
    const isJson = contentType.includes('application/json');
    const isPost = method.toUpperCase() === 'POST';
    const isChatCompletions = requestPath.includes('/chat/completions');

    // Only intercept POST /chat/completions with JSON body
    if (!isJson || !isPost || !isChatCompletions) {
      await this.forwardRaw(req, res, fullUpstreamUrl);
      return;
    }

    try {
      const rawBody = await this.readBody(req);
      let parsed: unknown;
      try {
        parsed = rawBody.length ? JSON.parse(rawBody) : {};
      } catch {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'Invalid JSON in request body' }));
        return;
      }

      const isStreaming = isRecord(parsed) && parsed.stream === true;

      if (isStreaming) {
        await this.forwardStreaming(req, res, fullUpstreamUrl, rawBody);
      } else {
        await this.forwardBuffered(req, res, fullUpstreamUrl, rawBody);
      }
    } catch (error) {
      const err = error as Error;
      this.writeLog('error', `[openai-response-proxy] Error: ${err.message}`);
      if (!res.headersSent) {
        res.writeHead(502, { 'Content-Type': 'application/json' });
      }
      res.end(JSON.stringify({ error: { message: err.message, type: 'proxy_error' } }));
    }
  }

  /**
   * Forward request without modification (non-chat-completions endpoints).
   */
  private forwardRaw(
    originalReq: http.IncomingMessage,
    clientRes: http.ServerResponse,
    upstreamUrl: URL
  ): Promise<void> {
    return new Promise((resolve, reject) => {
      const upstreamReq = http.request(
        {
          protocol: upstreamUrl.protocol,
          hostname: upstreamUrl.hostname,
          port: upstreamUrl.port,
          path: upstreamUrl.pathname + upstreamUrl.search,
          method: originalReq.method,
          timeout: this.config.timeoutMs,
          headers: this.buildForwardHeaders(originalReq.headers),
        },
        (upstreamRes) => {
          clientRes.writeHead(upstreamRes.statusCode || 200, upstreamRes.headers);
          upstreamRes.pipe(clientRes);
          upstreamRes.on('end', () => resolve());
          upstreamRes.on('error', reject);
        }
      );

      upstreamReq.on('timeout', () => upstreamReq.destroy(new Error('Upstream request timeout')));
      upstreamReq.on('error', reject);
      originalReq.pipe(upstreamReq);
    });
  }

  /**
   * Forward buffered (non-streaming) chat completion request.
   * Sanitizes the response before sending to client.
   */
  private forwardBuffered(
    originalReq: http.IncomingMessage,
    clientRes: http.ServerResponse,
    upstreamUrl: URL,
    bodyString: string
  ): Promise<void> {
    return new Promise((resolve, reject) => {
      const upstreamReq = http.request(
        {
          protocol: upstreamUrl.protocol,
          hostname: upstreamUrl.hostname,
          port: upstreamUrl.port,
          path: upstreamUrl.pathname + upstreamUrl.search,
          method: originalReq.method,
          timeout: this.config.timeoutMs,
          headers: this.buildForwardHeaders(originalReq.headers, bodyString),
        },
        (upstreamRes) => {
          const chunks: Buffer[] = [];

          upstreamRes.on('data', (chunk: Buffer) => chunks.push(chunk));
          upstreamRes.on('end', () => {
            try {
              const responseBody = Buffer.concat(chunks).toString('utf8');
              const responseContentType = upstreamRes.headers['content-type'] || '';
              const statusCode = upstreamRes.statusCode || 200;

              // Only sanitize successful JSON responses
              if (
                responseContentType.includes('application/json') &&
                statusCode >= 200 &&
                statusCode < 300
              ) {
                try {
                  const parsed = JSON.parse(responseBody);
                  if (isRecord(parsed)) {
                    const { data: sanitized, fixes } = sanitizeBufferedResponse(parsed);

                    if (fixes.length > 0) {
                      this.writeLog(
                        'warn',
                        `[openai-response-proxy] Sanitized buffered response: ${fixes.join('; ')}`
                      );
                    }

                    const modifiedResponse = JSON.stringify(sanitized);
                    const headers = { ...upstreamRes.headers };
                    headers['content-length'] = String(Buffer.byteLength(modifiedResponse));

                    clientRes.writeHead(statusCode, headers);
                    clientRes.end(modifiedResponse);
                    resolve();
                    return;
                  }
                } catch {
                  // JSON parse failed, pass through unchanged
                }
              }

              // Pass through unchanged (error responses, non-JSON, etc.)
              clientRes.writeHead(statusCode, upstreamRes.headers);
              clientRes.end(responseBody);
              resolve();
            } catch (err) {
              reject(err);
            }
          });
          upstreamRes.on('error', reject);
        }
      );

      upstreamReq.on('timeout', () => upstreamReq.destroy(new Error('Upstream request timeout')));
      upstreamReq.on('error', reject);
      upstreamReq.write(bodyString);
      upstreamReq.end();
    });
  }

  /**
   * Forward streaming (SSE) chat completion request.
   * Sanitizes each SSE chunk and handles mid-stream errors.
   */
  private forwardStreaming(
    originalReq: http.IncomingMessage,
    clientRes: http.ServerResponse,
    upstreamUrl: URL,
    bodyString: string
  ): Promise<void> {
    return new Promise((resolve, reject) => {
      const upstreamReq = http.request(
        {
          protocol: upstreamUrl.protocol,
          hostname: upstreamUrl.hostname,
          port: upstreamUrl.port,
          path: upstreamUrl.pathname + upstreamUrl.search,
          method: originalReq.method,
          timeout: this.config.timeoutMs,
          headers: this.buildForwardHeaders(originalReq.headers, bodyString),
        },
        (upstreamRes) => {
          const statusCode = upstreamRes.statusCode || 200;

          // If upstream returned an error status, buffer and forward as-is
          if (statusCode >= 400) {
            const chunks: Buffer[] = [];
            upstreamRes.on('data', (chunk: Buffer) => chunks.push(chunk));
            upstreamRes.on('end', () => {
              clientRes.writeHead(statusCode, upstreamRes.headers);
              clientRes.end(Buffer.concat(chunks));
              resolve();
            });
            upstreamRes.on('error', reject);
            return;
          }

          clientRes.writeHead(statusCode, upstreamRes.headers);

          // Persistent chunk ID for this stream (all chunks in a stream share the same id)
          let streamChunkId: string | null = null;
          let buffer = '';
          let hasReceivedValidChunk = false;

          upstreamRes.on('data', (chunk: Buffer) => {
            buffer += chunk.toString('utf8');

            // Process complete SSE events (separated by double newline)
            const events = buffer.split('\n\n');
            buffer = events.pop() || ''; // Keep incomplete event in buffer

            for (const event of events) {
              if (!event.trim()) continue;

              const processedEvent = this.processSSEEvent(event, streamChunkId, (id) => {
                streamChunkId = id;
              });

              if (processedEvent.hasValidChunk) {
                hasReceivedValidChunk = true;
              }

              const canContinue = clientRes.write(processedEvent.output + '\n\n');
              if (!canContinue) {
                upstreamRes.pause();
                clientRes.once('drain', () => upstreamRes.resume());
              }
            }
          });

          upstreamRes.on('end', () => {
            try {
              // Process remaining buffer
              if (buffer.trim()) {
                const processedEvent = this.processSSEEvent(buffer, streamChunkId, (id) => {
                  streamChunkId = id;
                });
                if (processedEvent.hasValidChunk) {
                  hasReceivedValidChunk = true;
                }
                clientRes.write(processedEvent.output + '\n\n');
              }

              // If stream ended without any valid chunks, inject a synthetic error
              if (!hasReceivedValidChunk) {
                this.writeLog(
                  'warn',
                  '[openai-response-proxy] Stream ended without valid chunks. Injecting synthetic error response.'
                );
                const errorChunk = buildStreamingErrorChunk({
                  error: { message: 'Upstream returned empty stream', type: 'server_error' },
                });
                clientRes.write(errorChunk);
              }

              clientRes.end();
            } catch {
              // Client may have disconnected
            }
            resolve();
          });

          upstreamRes.on('error', reject);
        }
      );

      upstreamReq.on('timeout', () => upstreamReq.destroy(new Error('Upstream request timeout')));
      upstreamReq.on('error', reject);
      upstreamReq.write(bodyString);
      upstreamReq.end();
    });
  }

  /**
   * Process a single SSE event, sanitizing chat completion chunks
   * and converting mid-stream errors to valid chunks.
   */
  private processSSEEvent(
    event: string,
    currentStreamId: string | null,
    setStreamId: (id: string) => void
  ): { output: string; hasValidChunk: boolean } {
    const lines = event.split('\n');
    const processedLines: string[] = [];
    let hasValidChunk = false;

    for (const line of lines) {
      if (!line.startsWith('data: ')) {
        // Non-data lines (event:, id:, etc.) pass through
        processedLines.push(line);
        continue;
      }

      const jsonStr = line.slice(6); // Remove 'data: ' prefix

      // [DONE] marker passes through
      if (jsonStr.trim() === '[DONE]') {
        processedLines.push(line);
        continue;
      }

      try {
        const data = JSON.parse(jsonStr);

        // Handle mid-stream error responses
        if (isErrorResponse(data)) {
          this.writeLog(
            'warn',
            `[openai-response-proxy] Mid-stream error intercepted: ${JSON.stringify(data.error)}`
          );
          // Convert error to a valid chat completion chunk
          const errorChunk = buildStreamingErrorChunk(data as Record<string, unknown>);
          processedLines.push(errorChunk.trimEnd());
          hasValidChunk = true;
          continue;
        }

        if (isRecord(data)) {
          const { data: sanitized, fixes } = sanitizeStreamingChunk(data);

          // Maintain consistent stream ID across all chunks
          if (currentStreamId && typeof sanitized.id === 'string') {
            // Use the first valid ID we see for the entire stream
          } else if (typeof sanitized.id === 'string' && sanitized.id) {
            setStreamId(sanitized.id);
          }

          if (fixes.length > 0) {
            this.writeLog(
              'warn',
              `[openai-response-proxy] Sanitized streaming chunk: ${fixes.join('; ')}`
            );
          }

          processedLines.push('data: ' + JSON.stringify(sanitized));
          hasValidChunk = true;
          continue;
        }

        // Not a record, pass through
        processedLines.push(line);
      } catch {
        // Not valid JSON, pass through unchanged
        processedLines.push(line);
      }
    }

    return { output: processedLines.join('\n'), hasValidChunk };
  }
}
