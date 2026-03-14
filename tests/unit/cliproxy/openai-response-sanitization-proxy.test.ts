/**
 * Tests for OpenAI Response Sanitization Proxy
 *
 * Tests the sanitization logic for buffered and streaming OpenAI responses.
 */

import { describe, it, expect, beforeAll, afterAll, beforeEach } from 'bun:test';
import * as http from 'http';
import { OpenAIResponseSanitizationProxy } from '../../../src/cliproxy/openai-response-sanitization-proxy';

// Mock upstream server
let mockUpstream: http.Server;
let mockUpstreamPort: number;
let lastRequest: { body: unknown; headers: http.IncomingHttpHeaders } | null = null;

let mockResponse: {
  status: number;
  body: unknown;
  stream?: boolean;
  headers?: Record<string, string>;
} = {
  status: 200,
  body: {},
};

beforeAll(async () => {
  await new Promise<void>((resolve) => {
    mockUpstream = http.createServer((req, res) => {
      const chunks: Buffer[] = [];

      req.on('data', (chunk) => chunks.push(chunk));
      req.on('end', () => {
        const body = Buffer.concat(chunks).toString('utf8');
        lastRequest = {
          body: body ? JSON.parse(body) : null,
          headers: req.headers,
        };

        if (mockResponse.stream) {
          res.writeHead(mockResponse.status, {
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            Connection: 'keep-alive',
          });
          const events = mockResponse.body as string[];
          for (const event of events) {
            res.write(event);
          }
          res.end();
        } else {
          const responseHeaders: Record<string, string> = {
            'Content-Type': 'application/json',
            ...(mockResponse.headers || {}),
          };
          res.writeHead(mockResponse.status, responseHeaders);
          res.end(JSON.stringify(mockResponse.body));
        }
      });
    });

    mockUpstream.listen(0, '127.0.0.1', () => {
      const addr = mockUpstream.address();
      mockUpstreamPort = typeof addr === 'object' && addr ? addr.port : 0;
      resolve();
    });
  });
});

afterAll(() => {
  mockUpstream?.close();
});

beforeEach(() => {
  lastRequest = null;
  mockResponse = { status: 200, body: {} };
});

function makeRequest(
  proxyPort: number,
  options: {
    method?: string;
    path?: string;
    body?: unknown;
    headers?: Record<string, string>;
  }
): Promise<{ status: number; body: string; headers: http.IncomingHttpHeaders }> {
  return new Promise((resolve, reject) => {
    const bodyStr = options.body ? JSON.stringify(options.body) : undefined;
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port: proxyPort,
        method: options.method || 'POST',
        path: options.path || '/v1/chat/completions',
        headers: {
          'Content-Type': 'application/json',
          ...(options.headers || {}),
          ...(bodyStr ? { 'Content-Length': String(Buffer.byteLength(bodyStr)) } : {}),
        },
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (chunk) => chunks.push(chunk));
        res.on('end', () => {
          resolve({
            status: res.statusCode || 0,
            body: Buffer.concat(chunks).toString('utf8'),
            headers: res.headers,
          });
        });
        res.on('error', reject);
      }
    );

    req.on('error', reject);
    if (bodyStr) req.write(bodyStr);
    req.end();
  });
}

describe('OpenAIResponseSanitizationProxy', () => {
  let proxy: OpenAIResponseSanitizationProxy;
  let proxyPort: number;

  beforeAll(async () => {
    proxy = new OpenAIResponseSanitizationProxy({
      upstreamBaseUrl: `http://127.0.0.1:${mockUpstreamPort}`,
      verbose: false,
    });
    proxyPort = await proxy.start();
  });

  afterAll(() => {
    proxy?.stop();
  });

  describe('buffered responses', () => {
    it('passes through valid responses unchanged', async () => {
      const validResponse = {
        id: 'chatcmpl-abc123',
        object: 'chat.completion',
        created: 1700000000,
        model: 'gpt-4',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content: 'Hello!' },
            finish_reason: 'stop',
          },
        ],
      };

      mockResponse = { status: 200, body: validResponse };

      const res = await makeRequest(proxyPort, {
        body: { model: 'gpt-4', messages: [{ role: 'user', content: 'Hi' }] },
      });

      expect(res.status).toBe(200);
      const parsed = JSON.parse(res.body);
      expect(parsed.id).toBe('chatcmpl-abc123');
      expect(parsed.choices[0].message.content).toBe('Hello!');
    });

    it('fixes null response id', async () => {
      const badResponse = {
        id: null,
        object: 'chat.completion',
        created: 1700000000,
        model: 'gpt-4',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content: 'Hello!' },
            finish_reason: 'stop',
          },
        ],
      };

      mockResponse = { status: 200, body: badResponse };

      const res = await makeRequest(proxyPort, {
        body: { model: 'gpt-4', messages: [{ role: 'user', content: 'Hi' }] },
      });

      expect(res.status).toBe(200);
      const parsed = JSON.parse(res.body);
      expect(typeof parsed.id).toBe('string');
      expect(parsed.id.length).toBeGreaterThan(0);
      expect(parsed.id).toStartWith('chatcmpl-ccs-');
    });

    it('fixes numeric response id', async () => {
      const badResponse = {
        id: 12345,
        object: 'chat.completion',
        created: 1700000000,
        model: 'gpt-4',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content: 'Hello!' },
            finish_reason: 'stop',
          },
        ],
      };

      mockResponse = { status: 200, body: badResponse };

      const res = await makeRequest(proxyPort, {
        body: { model: 'gpt-4', messages: [{ role: 'user', content: 'Hi' }] },
      });

      const parsed = JSON.parse(res.body);
      expect(typeof parsed.id).toBe('string');
      expect(parsed.id).toStartWith('chatcmpl-ccs-');
    });

    it('fixes null tool_call ids', async () => {
      const badResponse = {
        id: 'chatcmpl-valid',
        object: 'chat.completion',
        created: 1700000000,
        model: 'gpt-4',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: null,
              tool_calls: [
                {
                  id: null,
                  type: 'function',
                  function: { name: 'get_weather', arguments: '{"city":"SF"}' },
                },
                {
                  id: '',
                  type: 'function',
                  function: { name: 'get_time', arguments: '{}' },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      };

      mockResponse = { status: 200, body: badResponse };

      const res = await makeRequest(proxyPort, {
        body: { model: 'gpt-4', messages: [{ role: 'user', content: 'Hi' }] },
      });

      const parsed = JSON.parse(res.body);
      expect(parsed.id).toBe('chatcmpl-valid');
      const toolCalls = parsed.choices[0].message.tool_calls;
      expect(typeof toolCalls[0].id).toBe('string');
      expect(toolCalls[0].id).toStartWith('call_ccs_');
      expect(typeof toolCalls[1].id).toBe('string');
      expect(toolCalls[1].id).toStartWith('call_ccs_');
      // Each tool call should get a unique id
      expect(toolCalls[0].id).not.toBe(toolCalls[1].id);
    });

    it('passes through error responses unchanged', async () => {
      const errorResponse = {
        error: { message: 'Rate limit exceeded', type: 'rate_limit_error' },
      };

      mockResponse = { status: 429, body: errorResponse };

      const res = await makeRequest(proxyPort, {
        body: { model: 'gpt-4', messages: [{ role: 'user', content: 'Hi' }] },
      });

      expect(res.status).toBe(429);
      const parsed = JSON.parse(res.body);
      expect(parsed.error.message).toBe('Rate limit exceeded');
    });
  });

  describe('streaming responses', () => {
    it('fixes null id in streaming chunks', async () => {
      const chunks = [
        `data: ${JSON.stringify({ id: null, object: 'chat.completion.chunk', choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] })}\n\n`,
        `data: ${JSON.stringify({ id: null, object: 'chat.completion.chunk', choices: [{ index: 0, delta: { content: 'Hi' }, finish_reason: null }] })}\n\n`,
        `data: ${JSON.stringify({ id: null, object: 'chat.completion.chunk', choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] })}\n\n`,
        'data: [DONE]\n\n',
      ];

      mockResponse = { status: 200, body: chunks, stream: true };

      const res = await makeRequest(proxyPort, {
        body: { model: 'gpt-4', messages: [{ role: 'user', content: 'Hi' }], stream: true },
      });

      expect(res.status).toBe(200);

      // Parse SSE events
      const events = res.body
        .split('\n\n')
        .filter((e) => e.trim())
        .map((e) => e.trim());

      // Should have data events + [DONE]
      const dataEvents = events.filter((e) => e.startsWith('data: ') && !e.includes('[DONE]'));
      expect(dataEvents.length).toBeGreaterThanOrEqual(3);

      for (const event of dataEvents) {
        const json = JSON.parse(event.replace('data: ', ''));
        expect(typeof json.id).toBe('string');
        expect(json.id.length).toBeGreaterThan(0);
      }
    });

    it('handles mid-stream error responses', async () => {
      const chunks = [
        `data: ${JSON.stringify({ id: 'chatcmpl-ok', object: 'chat.completion.chunk', choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] })}\n\n`,
        `data: ${JSON.stringify({ error: { message: 'context canceled', type: 'server_error' } })}\n\n`,
      ];

      mockResponse = { status: 200, body: chunks, stream: true };

      const res = await makeRequest(proxyPort, {
        body: { model: 'gpt-4', messages: [{ role: 'user', content: 'Hi' }], stream: true },
      });

      expect(res.status).toBe(200);
      // The error should be converted to a valid chunk, not crash the parser
      expect(res.body).toContain('[Proxy Error]');
      expect(res.body).toContain('context canceled');
      expect(res.body).toContain('[DONE]');
    });

    it('fixes null tool_call ids in streaming deltas', async () => {
      const chunks = [
        `data: ${JSON.stringify({ id: 'chatcmpl-ok', object: 'chat.completion.chunk', choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id: null, type: 'function', function: { name: 'get_weather', arguments: '' } }] }, finish_reason: null }] })}\n\n`,
        `data: ${JSON.stringify({ id: 'chatcmpl-ok', object: 'chat.completion.chunk', choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '{"city' } }] }, finish_reason: null }] })}\n\n`,
        `data: ${JSON.stringify({ id: 'chatcmpl-ok', object: 'chat.completion.chunk', choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] })}\n\n`,
        'data: [DONE]\n\n',
      ];

      mockResponse = { status: 200, body: chunks, stream: true };

      const res = await makeRequest(proxyPort, {
        body: { model: 'gpt-4', messages: [{ role: 'user', content: 'Hi' }], stream: true },
      });

      expect(res.status).toBe(200);

      const events = res.body
        .split('\n\n')
        .filter((e) => e.trim() && e.startsWith('data: ') && !e.includes('[DONE]'))
        .map((e) => JSON.parse(e.trim().replace('data: ', '')));

      // First chunk should have the tool_call id fixed
      const firstChunk = events[0];
      const toolCall = firstChunk.choices?.[0]?.delta?.tool_calls?.[0];
      if (toolCall && 'id' in toolCall) {
        expect(typeof toolCall.id).toBe('string');
        expect(toolCall.id).toStartWith('call_ccs_');
      }
    });
  });

  describe('non-chat-completions passthrough', () => {
    it('forwards non-chat-completions requests unchanged', async () => {
      const modelsResponse = {
        object: 'list',
        data: [{ id: 'gpt-4', object: 'model' }],
      };

      mockResponse = { status: 200, body: modelsResponse };

      const res = await makeRequest(proxyPort, {
        method: 'GET',
        path: '/v1/models',
      });

      expect(res.status).toBe(200);
      const parsed = JSON.parse(res.body);
      expect(parsed.object).toBe('list');
    });
  });

  describe('proxy lifecycle', () => {
    it('returns port after start', () => {
      expect(proxy.getPort()).toBe(proxyPort);
      expect(proxyPort).toBeGreaterThan(0);
    });

    it('can start and stop a new proxy instance', async () => {
      const tempProxy = new OpenAIResponseSanitizationProxy({
        upstreamBaseUrl: `http://127.0.0.1:${mockUpstreamPort}`,
      });
      const port = await tempProxy.start();
      expect(port).toBeGreaterThan(0);
      expect(tempProxy.getPort()).toBe(port);

      tempProxy.stop();
      expect(tempProxy.getPort()).toBeNull();
    });
  });
});
