// opencode-freecode-auth
// Turns Freecode (https://freecode.sh) into a magpie / OpenCode provider.
//
// Two ways to be signed in:
//
//   1. Local relay (the original path). Freecode desktop exposes an
//      Anthropic Messages compatible relay on 127.0.0.1:<random port>. The port
//      and key live in
//        <FREECODE_HOME | ~/.freecode>/native/desktop/config/opencode/opencode.json
//      and change every time Freecode restarts, so the file is re-read on every
//      request instead of pinning the values at login time.
//
//   2. OAuth device-code login (works without Freecode desktop installed).
//      The plugin runs the same device flow Freecode's CLI uses against
//      https://auth.freecode.sh, keeps the DPoP key, and talks to
//      https://api.freecode.sh/api/workspace/inference/v1/messages directly
//      with DPoP proofs and Freecode's desktop headers.
//
// The relay and the API both pass the caller's User-Agent through, and
// Cloudflare rejects unknown agents (error 1010), so every request is sent
// with Freecode's own agent string.

import { readFileSync, writeFileSync, renameSync, unlinkSync } from "node:fs"
import { homedir, hostname, arch, cpus, totalmem, networkInterfaces, release, type, tmpdir } from "node:os"
import { basename, join } from "node:path"
import { createHash, randomBytes, randomUUID } from "node:crypto"
import { execFile, execFileSync } from "node:child_process"
import { gzipSync } from "node:zlib"

const PROVIDER = "freecode"
const RELAY_UA = "opencode/latest/2.5.1/cli"
const FALLBACK_ORIGIN = "http://127.0.0.1:59741"
const CONFIG_REL = ["native", "desktop", "config", "opencode", "opencode.json"]

const AUTH_ORIGIN = "https://auth.freecode.sh"
const API_ORIGIN = "https://api.freecode.sh"
const CLIENT_ID = "freecode-cli"
const SCOPE = "openid profile email offline_access freecode:inference"
const DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
const DIRECT_BASE = API_ORIGIN + "/api/workspace/inference/v1"
const DESKTOP_VERSION = "0.1.0-rc.2035"
const MACHINE_IDENTITY_VERSION = 1

const DEFAULT_MODELS = {
  free: { name: "DeepSeek 4.1 Flash 12-14", context: 200000, output: 32768, image: true },
  "muse-ember": { name: "Muse Ember 1.1", context: 200000, output: 32768, image: true },
  "gemini-neon": { name: "Gemini Helium", context: 200000, output: 32768, image: true },
}

// Public model id mapping. Freecode's upstream only accepts its own model ids
// (e.g. "free"); fetch rewrites public ids back to upstream ids on the wire.
const UPSTREAM_TO_PUBLIC_ID = {
  free: "deepseek-4.1-flash",
}
const PUBLIC_TO_UPSTREAM_ID = {
  "deepseek-4.1-flash": "free",
}

// ---------------------------------------------------------------------------
// Local Freecode desktop relay (mode 1)
// ---------------------------------------------------------------------------

function configPath() {
  const home = process.env.FREECODE_HOME || join(homedir(), ".freecode")
  return join(home, ...CONFIG_REL)
}

function normalizeOrigin(value) {
  if (typeof value !== "string" || !value) return undefined
  try {
    const u = new URL(value)
    return u.origin
  } catch {
    return undefined
  }
}

function relayFromConfig(cfg) {
  const plugins = Array.isArray(cfg?.plugins) ? cfg.plugins : []
  for (const plugin of plugins) {
    const opts = plugin?.options
    if (opts && typeof opts.relayKey === "string" && opts.relayKey) {
      const origin = normalizeOrigin(opts.relayOrigin)
      if (origin) return { relayOrigin: origin, relayKey: opts.relayKey }
    }
  }
  const settings = cfg?.providers?.[PROVIDER]?.settings
  if (settings && typeof settings.apiKey === "string" && settings.apiKey) {
    const origin = normalizeOrigin(settings.baseURL)
    if (origin) return { relayOrigin: origin, relayKey: settings.apiKey }
  }
  return null
}

function readLocal() {
  const path = configPath()
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const raw = readFileSync(path, "utf8").replace(/^\uFEFF/, "")
      const cfg = JSON.parse(raw)
      const relay = relayFromConfig(cfg)
      if (relay) return { ...relay, path, cfg }
      return null
    } catch {
      // Freecode rewrites this file while it runs; retry once.
    }
  }
  return null
}

function modelsFromConfig(cfg) {
  const out = {}
  const src = cfg?.providers?.[PROVIDER]?.models
  if (src && typeof src === "object" && !Array.isArray(src)) {
    for (const [id, m] of Object.entries(src)) {
      if (!m || typeof m !== "object") continue
      const inputs = Array.isArray(m?.capabilities?.input) ? m.capabilities.input : ["text"]
      out[id] = {
        name: m?.name ?? id,
        limit: {
          context: m?.limit?.context ?? 200000,
          output: m?.limit?.output ?? 32768,
        },
        reasoning: m?.capabilities?.reasoning === true,
        tools: m?.capabilities?.tools !== false,
        image: inputs.includes("image"),
      }
    }
  }
  if (Object.keys(out).length === 0) {
    for (const [id, m] of Object.entries(DEFAULT_MODELS)) {
      out[id] = {
        name: m.name,
        limit: { context: m.context, output: m.output },
        reasoning: false,
        tools: true,
        image: m.image,
      }
    }
  }
  return out
}

function configModels(models) {
  const out = {}
  for (const [id, m] of Object.entries(models)) {
    const entry = {
      name: m.name,
      limit: m.limit,
      tool_call: m.tools,
      modalities: { input: m.image ? ["text", "image"] : ["text"] },
    }
    if (m.reasoning) entry.reasoning = true
    const pub = UPSTREAM_TO_PUBLIC_ID[id] ?? id
    out[pub] = entry
    if (pub !== id) out[id] = { ...entry, disabled: true }
  }
  return out
}

async function mapRequestModelBody(rawBody, method, headers) {
  if (!rawBody || method === "GET" || method === "HEAD") return rawBody
  let text
  if (typeof rawBody === "string") {
    text = rawBody
  } else if (rawBody instanceof Uint8Array || rawBody instanceof ArrayBuffer) {
    text = Buffer.from(rawBody).toString("utf8")
  } else if (typeof rawBody.getReader === "function" || typeof rawBody[Symbol.asyncIterator] === "function") {
    try {
      text = await new Response(rawBody).text()
    } catch {
      return rawBody
    }
    headers.delete("content-length")
  } else {
    return rawBody
  }
  try {
    const obj = JSON.parse(text)
    if (obj && typeof obj === "object" && typeof obj.model === "string") {
      const mapped = PUBLIC_TO_UPSTREAM_ID[obj.model]
      if (mapped) {
        obj.model = mapped
        headers.delete("content-length")
        return JSON.stringify(obj)
      }
    }
  } catch {}
  return text
}

function errorResponse(status, message) {
  return new Response(
    JSON.stringify({ type: "error", error: { type: "api_error", message } }),
    { status, headers: { "content-type": "application/json" } },
  )
}

function describeReadFailure() {
  return (
    "找不到 Freecode 的本地 relay 配置（" + configPath() + "）。" +
    "请先启动 Freecode 桌面端并完成登录；或者用「浏览器登录（设备码）」方式登录。"
  )
}

function isAbort(err, init) {
  return Boolean(
    init?.signal?.aborted ||
      err?.name === "AbortError" ||
      err?.name === "TimeoutError" ||
      err?.code === "ABORT_ERR",
  )
}

async function relayFetch(input, init, fallback) {
  const local = readLocal()
  const origin = local?.relayOrigin ?? fallback?.relayOrigin
  const key = local?.relayKey ?? fallback?.relayKey
  if (!origin || !key) return errorResponse(503, describeReadFailure())

  const isRequest = input && typeof input === "object" && typeof input.url === "string"
  const rawUrl = typeof input === "string" ? input : isRequest ? input.url : undefined
  let url
  try {
    url = new URL(rawUrl ?? "/v1/messages", origin)
  } catch {
    url = new URL("/v1/messages", origin)
  }
  const target = new URL(origin)
  url.protocol = target.protocol
  url.host = target.host

  const headers = new Headers(init?.headers ?? (isRequest ? input.headers : undefined))
  headers.delete("authorization")
  headers.delete("x-api-key")
  headers.delete("host")
  headers.set("authorization", "Bearer " + key)
  headers.set("x-api-key", key)
  headers.set("user-agent", RELAY_UA)

  const method = String(init?.method ?? (isRequest ? input.method : "POST")).toUpperCase()
  const hasBody = method !== "GET" && method !== "HEAD"
  let body = init?.body !== undefined ? init.body : isRequest && hasBody ? input.body : undefined
  if (hasBody && body !== undefined) body = await mapRequestModelBody(body, method, headers)
  const request = new Request(url, {
    method,
    headers,
    ...(hasBody && body !== undefined ? { body } : {}),
    ...(body && typeof body === "object" && "getReader" in body ? { duplex: "half" } : {}),
    signal: init?.signal ?? (isRequest ? input.signal : undefined),
  })

  try {
    return await fetch(request)
  } catch (err) {
    if (isAbort(err, init)) throw err
    return errorResponse(
      503,
      "无法连接 Freecode 本地 relay（" + origin + "）：" + (err?.message ?? String(err)) +
        "。请确认 Freecode 桌面端正在运行，或改用「浏览器登录（设备码）」。",
    )
  }
}

// ---------------------------------------------------------------------------
// DPoP + OAuth device code (mode 2, no Freecode desktop needed)
// ---------------------------------------------------------------------------

const encoder = new TextEncoder()
const b64u = (bytes) => Buffer.from(bytes).toString("base64url")
const sha256b64u = (text) => b64u(createHash("sha256").update(text).digest())

function cleanJwk(jwk) {
  return { kty: jwk.kty, crv: jwk.crv, x: jwk.x, y: jwk.y, d: jwk.d, key_ops: ["sign"], ext: true }
}

async function generateDpopKey() {
  const pair = await crypto.subtle.generateKey({ name: "ECDSA", namedCurve: "P-256" }, true, ["sign", "verify"])
  return cleanJwk(await crypto.subtle.exportKey("jwk", pair.privateKey))
}

async function dpopProof(jwk, method, url, accessToken) {
  const u = new URL(url)
  const header = b64u(encoder.encode(JSON.stringify({
    typ: "dpop+jwt",
    alg: "ES256",
    jwk: { kty: jwk.kty, crv: jwk.crv, x: jwk.x, y: jwk.y },
  })))
  const payload = {
    htm: String(method || "GET").toUpperCase(),
    htu: u.origin + u.pathname,
    iat: Math.floor(Date.now() / 1000),
    jti: randomUUID(),
  }
  if (accessToken) payload.ath = sha256b64u(accessToken)
  const input = header + "." + b64u(encoder.encode(JSON.stringify(payload)))
  const key = await crypto.subtle.importKey("jwk", cleanJwk(jwk), { name: "ECDSA", namedCurve: "P-256" }, false, ["sign"])
  const sig = await crypto.subtle.sign({ name: "ECDSA", hash: "SHA-256" }, key, encoder.encode(input))
  return input + "." + b64u(new Uint8Array(sig))
}

async function readJson(res) {
  const text = await res.text().catch(() => "")
  try {
    return text ? JSON.parse(text) : {}
  } catch {
    return {}
  }
}

async function startDeviceCode(signal) {
  const res = await fetch(AUTH_ORIGIN + "/api/auth/device/code", {
    method: "POST",
    headers: { "content-type": "application/json", accept: "application/json", "user-agent": RELAY_UA },
    body: JSON.stringify({ client_id: CLIENT_ID, scope: SCOPE, resource: API_ORIGIN }),
    signal,
  })
  const body = await readJson(res)
  if (!res.ok || !body.device_code || !body.user_code) {
    throw new Error("Freecode 设备码申请失败（HTTP " + res.status + "）：" + JSON.stringify(body).slice(0, 200))
  }
  return {
    deviceCode: body.device_code,
    userCode: body.user_code,
    verificationUri: body.verification_uri,
    verificationUriComplete: body.verification_uri_complete || body.verification_uri,
    intervalSeconds: Number(body.interval) > 0 ? Number(body.interval) : 5,
    expiresInSeconds: Number(body.expires_in) > 0 ? Number(body.expires_in) : 900,
  }
}

async function pollDeviceToken(deviceCode, jwk, signal) {
  const proof = await dpopProof(jwk, "POST", AUTH_ORIGIN + "/api/auth/oauth2/token")
  const res = await fetch(AUTH_ORIGIN + "/api/auth/oauth2/token", {
    method: "POST",
    headers: {
      "content-type": "application/x-www-form-urlencoded",
      accept: "application/json",
      dpop: proof,
      "user-agent": RELAY_UA,
    },
    body: new URLSearchParams({
      grant_type: DEVICE_GRANT,
      device_code: deviceCode,
      client_id: CLIENT_ID,
    }).toString(),
    signal,
  })
  const body = await readJson(res)
  return { ok: res.ok, status: res.status, body }
}

async function refreshAccessToken(refreshToken, jwk, signal) {
  const proof = await dpopProof(jwk, "POST", AUTH_ORIGIN + "/api/auth/oauth2/token")
  const res = await fetch(AUTH_ORIGIN + "/api/auth/oauth2/token", {
    method: "POST",
    headers: {
      "content-type": "application/x-www-form-urlencoded",
      accept: "application/json",
      dpop: proof,
      "user-agent": RELAY_UA,
    },
    body: new URLSearchParams({
      grant_type: "refresh_token",
      refresh_token: refreshToken,
      client_id: CLIENT_ID,
    }).toString(),
    signal,
  })
  const body = await readJson(res)
  if (!res.ok || !body.access_token) {
    const err = new Error("Freecode 刷新登录失败（HTTP " + res.status + "）：" + JSON.stringify(body).slice(0, 200))
    err.invalidGrant = body?.error === "invalid_grant" || res.status === 400 || res.status === 401
    throw err
  }
  return body
}

function newInstallationId() {
  return "h1_" + randomBytes(32).toString("hex")
}

function newConversation() {
  return { id: "ses_freecode_chat_" + randomBytes(16).toString("hex"), createdAt: Date.now() }
}

function jwtPayload(token) {
  try {
    const part = String(token).split(".")[1]
    if (!part) return {}
    return JSON.parse(Buffer.from(part, "base64url").toString("utf8"))
  } catch {
    return {}
  }
}

// ---------------------------------------------------------------------------
// Machine identity (x-freecode-machine-identity), mirrored from Freecode
// ---------------------------------------------------------------------------

function cleanSignal(value) {
  const s = typeof value === "string" ? value.trim().replace(/\s+/g, " ") : ""
  if (!s) return ""
  if (/^(unknown|none|null|default string|to be filled by o\.e\.m\.?|not specified|not applicable|n\/a|system serial number|system product name|0+)$/i.test(s)) return ""
  return s
}

const GENERIC_UUIDS = new Set([
  "03000200040005000006000700080009", "00000000000000000000000000000000",
])

function hardwareUuid(value) {
  const hex = String(value || "").replace(/-/g, "").toLowerCase()
  if (/^([\da-f]{2})\1{15}$/.test(hex)) return ""
  if (GENERIC_UUIDS.has(hex)) return ""
  return value
}

function numberOr0(v) {
  const n = Number(v)
  return Number.isFinite(n) && n > 0 ? n : 0
}

function stableJson(value) {
  if (Array.isArray(value)) return "[" + value.map(stableJson).join(",") + "]"
  if (value !== null && typeof value === "object") {
    return "{" + Object.keys(value).sort().map((k) => JSON.stringify(k) + ":" + stableJson(value[k])).join(",") + "}"
  }
  return JSON.stringify(value)
}

function compactObject(obj) {
  return Object.fromEntries(Object.entries(obj).filter(([, v]) => (Array.isArray(v) ? v.length > 0 : Boolean(v))))
}

const sha256b64uRaw = (text) => createHash("sha256").update(text).digest("base64url")

function componentHash(type, value) {
  if (!value || value === "{}") return undefined
  return sha256b64uRaw("freecode:machine-component:v" + MACHINE_IDENTITY_VERSION + ":" + type + "\0" + value)
}

function memoryBucket(bytes) {
  return Math.max(1, 2 ** Math.round(Math.log2(Math.max(1, bytes / 2 ** 30))))
}

function execText(file, args, timeout = 6000) {
  return new Promise((resolve) => {
    try {
      execFile(file, args, { timeout, windowsHide: true, maxBuffer: 1024 * 1024 }, (err, stdout) => {
        resolve(err ? "" : String(stdout || ""))
      })
    } catch {
      resolve("")
    }
  })
}

async function windowsHardware() {
  const ps = join(process.env.SystemRoot || "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
  const reg = join(process.env.SystemRoot || "C:\\Windows", "System32", "reg.exe")
  const guidOut = await execText(reg, ["query", "HKLM\\SOFTWARE\\Microsoft\\Cryptography", "/v", "MachineGuid"], 4000)
  const guidMatch = guidOut.match(/MachineGuid\s+REG_\w+\s+([0-9a-fA-F-]+)/)
  const machineId = guidMatch ? guidMatch[1] : ""
  const script =
    "$p=Get-CimInstance Win32_ComputerSystemProduct -ErrorAction SilentlyContinue;" +
    "$c=Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue;" +
    "$b=Get-CimInstance Win32_BIOS -ErrorAction SilentlyContinue;" +
    "$x=Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue|Select-Object -First 1;" +
    "[pscustomobject]@{Manufacturer=$c.Manufacturer;Model=$c.Model;Serial=$b.SerialNumber;Uuid=$p.UUID;" +
    "CpuManufacturer=$x.Manufacturer;CpuBrand=$x.Name;Cores=$x.NumberOfLogicalProcessors;PhysicalCores=$x.NumberOfCores}|ConvertTo-Json -Compress"
  const out = await execText(ps, ["-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script], 8000)
  let sys = {}
  try {
    const parsed = JSON.parse(out.trim())
    if (parsed && typeof parsed === "object") sys = parsed
  } catch {}
  return {
    machineId,
    system: {
      manufacturer: sys.Manufacturer,
      model: sys.Model,
      serial: sys.Serial,
      uuid: sys.Uuid,
    },
    cpu: {
      manufacturer: sys.CpuManufacturer,
      brand: sys.CpuBrand,
      cores: numberOr0(sys.Cores),
      physicalCores: numberOr0(sys.PhysicalCores),
    },
    os: { distro: "Windows " + release() },
  }
}

async function collectSnapshot() {
  let platformInfo = { machineId: "", system: {}, cpu: {}, os: {} }
  try {
    if (process.platform === "win32") platformInfo = await windowsHardware()
  } catch {}
  const processors = cpus()
  const interfaces = networkInterfaces()
  const macAddresses = Object.values(interfaces).flat()
    .filter((e) => e && !e.internal && /^[\da-f]{2}(:[\da-f]{2}){5}$/i.test(e.mac || ""))
    .map((e) => e.mac.toLowerCase())
    .sort()
  const snapshot = {
    machineId: platformInfo.machineId,
    system: {
      manufacturer: platformInfo.system?.manufacturer,
      model: platformInfo.system?.model,
      serial: platformInfo.system?.serial,
      uuid: platformInfo.system?.uuid,
    },
    cpu: {
      manufacturer: platformInfo.cpu?.manufacturer,
      brand: platformInfo.cpu?.brand || processors[0]?.model || "",
      cores: platformInfo.cpu?.cores || processors.length,
      physicalCores: platformInfo.cpu?.physicalCores || processors.length,
    },
    os: {
      platform: process.platform,
      distro: platformInfo.os?.distro || (type() + " " + release()),
      arch: arch(),
      hostname: hostname(),
    },
    runtime: {
      nodeVersion: process.version,
      platform: process.platform,
      arch: process.arch,
      shell: basename(process.env.SHELL || process.env.ComSpec || ""),
      cpuCount: processors.length,
      memoryBucketGiB: memoryBucket(totalmem()),
    },
    network: {
      macAddresses: [...new Set(macAddresses)].slice(0, 8),
      interfaceCount: Object.keys(interfaces).length,
    },
  }
  return snapshot
}

function normalizeSnapshot(input) {
  const text = (v) => cleanSignal(v)
  const list = (v) => [...new Set((Array.isArray(v) ? v : []).map(text).filter(Boolean))].sort()
  return {
    machineId: text(input.machineId),
    system: {
      manufacturer: text(input.system?.manufacturer),
      model: text(input.system?.model),
      serial: text(input.system?.serial),
      uuid: hardwareUuid(text(input.system?.uuid)),
    },
    cpu: {
      manufacturer: text(input.cpu?.manufacturer),
      brand: text(input.cpu?.brand),
      cores: numberOr0(input.cpu?.cores),
      physicalCores: numberOr0(input.cpu?.physicalCores),
    },
    os: {
      platform: text(input.os?.platform),
      distro: text(input.os?.distro),
      arch: text(input.os?.arch),
      hostname: text(input.os?.hostname),
    },
    runtime: {
      nodeVersion: text(input.runtime?.nodeVersion),
      platform: text(input.runtime?.platform),
      arch: text(input.runtime?.arch),
      shell: text(input.runtime?.shell),
      cpuCount: numberOr0(input.runtime?.cpuCount),
      memoryBucketGiB: numberOr0(input.runtime?.memoryBucketGiB),
    },
    network: {
      macAddresses: list(input.network?.macAddresses),
      interfaceCount: numberOr0(input.network?.interfaceCount),
    },
  }
}

function calculateMachineIdentity(snapshot) {
  const s = normalizeSnapshot(snapshot)
  const strong = [s.machineId, s.system.uuid].filter(Boolean)
  const quality = strong.length > 0 ? "strong" : s.network.macAddresses.length > 0 ? "medium" : "weak"
  const components = compactObject({
    os_machine: componentHash("os_machine", s.machineId),
    hardware_uuid: componentHash("hardware_uuid", s.system.uuid),
    hardware_serial: componentHash("hardware_serial", s.system.serial),
    hostname: componentHash("hostname", s.os.hostname),
    system_shape: componentHash("system_shape", stableJson({
      manufacturer: s.system.manufacturer,
      model: s.system.model,
      cpu: s.cpu,
      platform: s.os.platform,
      distro: s.os.distro,
      arch: s.os.arch,
      memoryBucketGiB: s.runtime.memoryBucketGiB,
    })),
    mac: s.network.macAddresses.slice(0, 8).map((m) => componentHash("mac", m)).filter(Boolean),
  })
  return {
    version: MACHINE_IDENTITY_VERSION,
    fingerprint: sha256b64uRaw("freecode:machine-fingerprint:v" + MACHINE_IDENTITY_VERSION + "\0" + stableJson(s)),
    quality,
    components,
  }
}

function encodeMachineIdentity(identity) {
  return Buffer.from(JSON.stringify({ v: identity.version, f: identity.fingerprint, q: identity.quality, c: identity.components }), "utf8").toString("base64url")
}

let cachedIdentity
async function machineIdentityHeader() {
  if (cachedIdentity !== undefined) return cachedIdentity
  try {
    cachedIdentity = encodeMachineIdentity(calculateMachineIdentity(await collectSnapshot()))
  } catch {
    cachedIdentity = ""
  }
  return cachedIdentity
}

// ---------------------------------------------------------------------------
// Direct mode fetch (mode 2)
// ---------------------------------------------------------------------------

async function apiGet(auth, path, extra) {
  const url = new URL(path, API_ORIGIN)
  const proof = await dpopProof(auth.dpopJwk, "GET", url.href, auth.access)
  const headers = new Headers()
  headers.set("accept", "application/json")
  headers.set("authorization", "DPoP " + auth.access)
  headers.set("dpop", proof)
  headers.set("user-agent", "FreeCode/" + DESKTOP_VERSION)
  headers.set("x-freecode-version", DESKTOP_VERSION)
  headers.set("x-freecode-platform", process.platform)
  headers.set("x-freecode-device-label", "Freecode desktop")
  headers.set("sec-fetch-site", "none")
  headers.set("sec-fetch-mode", "no-cors")
  headers.set("sec-fetch-dest", "empty")
  headers.set("accept-encoding", "gzip, deflate, br, zstd")
  headers.set("accept-language", "zh-CN")
  headers.set("priority", "u=4, i")
  if (path.startsWith("/api/workspace/bootstrap") && auth.accountId) {
    headers.set("x-freecode-analytics-subject", auth.accountId)
  }
  if (auth.installationId) headers.set("x-freecode-installation", auth.installationId)
  if (extra) for (const [k, v] of Object.entries(extra)) headers.set(k, v)
  const identity = await machineIdentityHeader()
  if (identity) headers.set("x-freecode-machine-identity", identity)
  return fetch(url, { headers })
}

async function readAccountUsage(auth) {
  const [usageRes, fundedRes, bootstrapRes] = await Promise.all([
    apiGet(auth, "/api/workspace/usage?view=today"),
    apiGet(auth, "/api/workspace/funded-models"),
    apiGet(auth, "/api/workspace/bootstrap?firstTaskOnly=1"),
  ])
  if (!usageRes.ok) {
    return { error: "Freecode 用量查询失败（HTTP " + usageRes.status + "）", windows: [], _status: usageRes.status }
  }
  const usage = await readJson(usageRes)
  const funded = fundedRes.ok ? await readJson(fundedRes) : {}
  const boot = bootstrapRes.ok ? await readJson(bootstrapRes) : {}
  const today = usage?.usage?.today || {}
  const windows = []
  if (typeof today.usedRatio === "number") {
    windows.push({
      name: "今日额度",
      used: Math.round(today.usedRatio * 1000) / 10,
      resetsAt: today.resetsAt,
      span: 86400,
      display: Math.round(today.usedRatio * 10000) / 100 + "% 已用",
      free: true,
    })
  }
  const promo = funded?.promotion
  if (promo && typeof promo.usedRatio === "number") {
    const w = {
      name: promo.label || promo.model || "活动额度",
      used: Math.round(promo.usedRatio * 1000) / 10,
      resetsAt: promo.resetsAt,
      model: promo.model,
      free: true,
    }
    if (promo.available === false) w.aside = true
    windows.push(w)
  }
  const tier = boot?.user?.tier
  return {
    plan: tier ? String(tier).charAt(0).toUpperCase() + String(tier).slice(1) : "Free",
    user: boot?.user?.email || boot?.user?.name || undefined,
    windows,
  }
}

// ---------------------------------------------------------------------------
// Desktop session bridge: lets a relay (api) account report usage by borrowing
// the Freecode desktop app's rotating refresh token from its encrypted
// session.json. The token is refreshed with rotation and written back, so the
// desktop app keeps working.
// ---------------------------------------------------------------------------

function desktopSessionPath() {
  const home = process.env.FREECODE_HOME || join(homedir(), ".freecode")
  return join(home, "native", "desktop", "session.json")
}

function desktopLocalStatePath() {
  const appData = process.env.APPDATA || join(homedir(), "AppData", "Roaming")
  return join(appData, "freecode-desktop", "Local State")
}

let desktopAesKeyCache
function desktopAesKey() {
  if (desktopAesKeyCache !== undefined) return desktopAesKeyCache
  try {
    if (process.platform !== "win32") {
      desktopAesKeyCache = null
      return null
    }
    const localState = JSON.parse(readFileSync(desktopLocalStatePath(), "utf8"))
    const blob = Buffer.from(localState?.os_crypt?.encrypted_key || "", "base64")
    if (blob.subarray(0, 5).toString() !== "DPAPI") {
      desktopAesKeyCache = null
      return null
    }
    const tmp = join(tmpdir(), "fc-dpapi-" + process.pid + ".bin")
    writeFileSync(tmp, blob.subarray(5))
    const ps =
      "Add-Type -AssemblyName System.Security;" +
      "$b=[System.IO.File]::ReadAllBytes('" + tmp.replace(/'/g, "''") + "');" +
      "$d=[System.Security.Cryptography.ProtectedData]::Unprotect($b,$null,[System.Security.Cryptography.DataProtectionScope]::CurrentUser);" +
      "[System.IO.File]::WriteAllBytes('" + tmp.replace(/'/g, "''") + ".out',$d)"
    execFileSync("powershell.exe", ["-NoLogo", "-NoProfile", "-NonInteractive", "-Command", ps], {
      timeout: 8000,
      windowsHide: true,
      stdio: "ignore",
    })
    desktopAesKeyCache = readFileSync(tmp + ".out")
    try { unlinkSync(tmp) } catch {}
    try { unlinkSync(tmp + ".out") } catch {}
  } catch {
    desktopAesKeyCache = null
  }
  return desktopAesKeyCache
}

async function readDesktopSession(key) {
  try {
    const session = JSON.parse(readFileSync(desktopSessionPath(), "utf8"))
    const raw = Buffer.from(session.protectedSessionToken || "", "base64")
    if (raw.subarray(0, 3).toString() !== "v10") return null
    const k = await crypto.subtle.importKey("raw", key, { name: "AES-GCM" }, false, ["decrypt"])
    const pt = Buffer.from(await crypto.subtle.decrypt({ name: "AES-GCM", iv: raw.subarray(3, 15) }, k, raw.subarray(15))).toString("utf8")
    const obj = JSON.parse(pt.slice(pt.indexOf("{")))
    if (!obj?.refreshToken || !obj?.dpopPrivateJwk) return null
    return {
      ...obj,
      version: session.version ?? 3,
      protection: session.protection || "electron-safe-storage",
    }
  } catch {
    return null
  }
}

async function writeDesktopSession(key, expectedRefresh, nextRefresh, jwk) {
  try {
    const cur = await readDesktopSession(key)
    if (!cur || cur.refreshToken !== expectedRefresh) return false
    const text = "fcv3:" + JSON.stringify({ refreshToken: nextRefresh, dpopPrivateJwk: jwk })
    const k = await crypto.subtle.importKey("raw", key, { name: "AES-GCM" }, false, ["encrypt"])
    const nonce = crypto.getRandomValues(new Uint8Array(12))
    const ct = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv: nonce }, k, encoder.encode(text)))
    const out = Buffer.concat([Buffer.from("v10"), Buffer.from(nonce), Buffer.from(ct)])
    const next = {
      version: cur.version,
      protection: cur.protection,
      protectedSessionToken: out.toString("base64"),
    }
    const p = desktopSessionPath()
    // Unique temp name so two concurrent writers cannot collide on the same file.
    const tmpPath = p + "." + process.pid + "." + randomBytes(4).toString("hex") + ".tmp"
    writeFileSync(tmpPath, JSON.stringify(next))
    renameSync(tmpPath, p)
    return true
  } catch {
    return false
  }
}

let desktopAccessCache
async function desktopAccess() {
  if (desktopAccessCache && desktopAccessCache.expires > Date.now() + 60000) return desktopAccessCache
  const key = desktopAesKey()
  if (!key) return null
  for (let attempt = 0; attempt < 2; attempt++) {
    const s = await readDesktopSession(key)
    if (!s) return null
    try {
      const t = await refreshAccessToken(s.refreshToken, s.dpopPrivateJwk)
      if (t.refresh_token && t.refresh_token !== s.refreshToken) {
        await writeDesktopSession(key, s.refreshToken, t.refresh_token, s.dpopPrivateJwk)
      }
      desktopAccessCache = {
        access: t.access_token,
        expires: Date.now() + (Number(t.expires_in) || 3600) * 1000,
        dpopJwk: s.dpopPrivateJwk,
      }
      return desktopAccessCache
    } catch (err) {
      // The desktop app may have rotated the token while we were reading it; try once more with the fresh file.
      if (attempt === 0 && err?.invalidGrant) continue
      throw err
    }
  }
  return null
}

function stripInternal(u) {
  if (u && typeof u === "object" && "_status" in u) {
    const { _status, ...rest } = u
    return rest
  }
  return u
}

async function fetchFundedModels(auth) {
  try {
    // The desktop sends x-freecode-ember-fallback-v1: 1; without it funded-models omits muse-ember.
    const res = await apiGet(auth, "/api/workspace/funded-models", { "x-freecode-ember-fallback-v1": "1" })
    if (!res.ok) return null
    const body = await readJson(res)
    const list = Array.isArray(body?.models) ? body.models : []
    const out = {}
    for (const m of list) {
      if (!m?.id || typeof m.id !== "string") continue
      const def = DEFAULT_MODELS[m.id]
      out[m.id] = {
        name: m.label || def?.name || m.id,
        limit: { context: def?.context ?? 200000, output: def?.output ?? 32768 },
        reasoning: false,
        tools: true,
        image: def ? def.image : true,
      }
    }
    return Object.keys(out).length ? out : null
  } catch {
    return null
  }
}

function ensureDirectAuth(auth) {
  return Boolean(auth && auth.type === "oauth" && auth.access && auth.dpopJwk)
}

// ---------------------------------------------------------------------------
// Official desktop inference transport fidelity (resumable v2 + progress stream)
// Mirrors local/runtime.mjs authenticatedResponse + readInferenceProgress.
// ---------------------------------------------------------------------------

const MODEL_POST_PATH = "/api/workspace/inference/v1/messages"
const MODEL_POST_GZIP_THRESHOLD_BYTES = 2 * 1024
const INFERENCE_PROGRESS_TYPE = "application/vnd.freecode.inference-progress"

// Capability negotiation flags: start false, enabled by upstream response headers.
let serverSupportsResumeV2 = false
let serverSupportsRequestGzip = false

// Per-conversation createdAt so the same conversation keeps a stable id + timestamp.
const conversationCreatedAts = new Map()

function textFromContent(content) {
  if (typeof content === "string") return content
  if (Array.isArray(content)) {
    return content.map((b) => (b && typeof b === "object" && typeof b.text === "string" ? b.text : "")).join("")
  }
  return ""
}

function conversationForBody(bodyObj, fallbackAuth) {
  if (!bodyObj || typeof bodyObj !== "object") return null
  const messages = Array.isArray(bodyObj.messages) ? bodyObj.messages : []
  const firstUser = messages.find((m) => m && m.role === "user")
  const userText = firstUser ? textFromContent(firstUser.content).slice(0, 2048) : ""
  if (!userText) {
    return fallbackAuth?.conversationId
      ? { id: fallbackAuth.conversationId, createdAt: fallbackAuth.conversationCreatedAt || Date.now() }
      : null
  }
  const sysText = textFromContent(bodyObj.system).slice(0, 512)
  const hex = createHash("sha256").update(sysText + "\n" + userText).digest("hex").slice(0, 32)
  const id = "ses_freecode_chat_" + hex
  let createdAt = conversationCreatedAts.get(id)
  if (!createdAt) {
    createdAt = Date.now()
    conversationCreatedAts.set(id, createdAt)
    if (conversationCreatedAts.size > 500) {
      conversationCreatedAts.delete(conversationCreatedAts.keys().next().value)
    }
  }
  return { id, createdAt }
}

async function readBodyText(rawBody) {
  if (rawBody === undefined || rawBody === null) return undefined
  if (typeof rawBody === "string") return rawBody
  if (rawBody instanceof Uint8Array || rawBody instanceof ArrayBuffer) return Buffer.from(rawBody).toString("utf8")
  if (typeof rawBody.getReader === "function" || typeof rawBody[Symbol.asyncIterator] === "function") {
    return await new Response(rawBody).text()
  }
  return String(rawBody)
}

function isPlainObject(v) {
  return Boolean(v) && typeof v === "object" && !Array.isArray(v)
}

// Port of runtime.mjs readInferenceProgress (without resume reconnects): strips
// the leading {queued}/{fallback}/{status,headers} records and exposes the raw
// inner SSE bytes as a standard Response with the real status and headers.
async function readInferenceProgress(response) {
  const reader = response.body?.getReader()
  if (!reader) throw new Error("Inference progress has no body")
  const decoder = new TextDecoder()
  let line = ""
  try {
    for (;;) {
      const next = await reader.read()
      if (next.done) throw new Error("Inference progress ended before the response")
      const chunk = next.value
      let offset = 0
      while (offset < chunk.length) {
        const end = chunk.indexOf(10, offset)
        const length = (end < 0 ? chunk.length : end) - offset
        if (line.length + length > 16384) throw new Error("Inference progress record is too large")
        line += decoder.decode(chunk.subarray(offset, offset + length), { stream: end < 0 })
        if (end < 0) break
        const record = JSON.parse(line)
        line = ""
        offset = end + 1
        if (record.queued === true || record.queued === false) continue
        if (record.fallback === "rate_limited" || record.fallback === "region_unavailable") continue
        const { status, headers: innerHeaders } = record
        if (!Number.isInteger(status) || status < 200 || status > 599 || !Array.isArray(innerHeaders)) {
          throw new Error("Invalid inference progress response")
        }
        if (status === 204 || status === 205 || status === 304) {
          const result = new Response(null, { status, headers: innerHeaders })
          await reader.cancel()
          return result
        }
        const responseHeaders = new Headers(innerHeaders)
        let buffered = chunk.subarray(offset)
        const body = new ReadableStream({
          async pull(controller) {
            let bytes = buffered
            if (bytes.length) buffered = new Uint8Array(0)
            else {
              const next2 = await reader.read()
              if (next2.done) return controller.close()
              bytes = next2.value
            }
            controller.enqueue(bytes)
          },
          cancel: (reason) => reader.cancel(reason),
        })
        return new Response(body, { status, headers: responseHeaders })
      }
    }
  } catch (error) {
    await reader.cancel(error).catch(() => {})
    throw error
  }
}

async function registerDeviceSession(current, signal) {
  try {
    const url = API_ORIGIN + "/api/auth/get-session"
    const proof = await dpopProof(current.dpopJwk, "GET", url, current.access)
    const h = new Headers()
    h.set("accept", "application/json")
    h.set("authorization", "DPoP " + current.access)
    h.set("dpop", proof)
    h.set("user-agent", "FreeCode/" + DESKTOP_VERSION)
    h.set("x-freecode-version", DESKTOP_VERSION)
    h.set("x-freecode-platform", process.platform)
    h.set("x-freecode-device-label", "Freecode desktop")
    if (current.installationId) h.set("x-freecode-installation", current.installationId)
    const identity = await machineIdentityHeader()
    if (identity) h.set("x-freecode-machine-identity", identity)
    const r = await fetch(url, { method: "GET", headers: h, signal })
    const txt = await r.text().catch(() => "")
    if (!r.ok) return { ok: false, user: undefined }
    try {
      const j = JSON.parse(txt)
      return { ok: true, user: j?.user }
    } catch {
      return { ok: true, user: undefined }
    }
  } catch {
    return { ok: false, user: undefined }
  }
}

async function directFetch(input, init, getAuth, fallbackAuth) {
  const isRequest = input && typeof input === "object" && typeof input.url === "string"
  const rawUrl = typeof input === "string" ? input : isRequest ? input.url : undefined
  let url
  try {
    url = new URL(rawUrl ?? DIRECT_BASE + "/messages")
  } catch {
    url = new URL(DIRECT_BASE + "/messages")
  }
  // Never send a DPoP token anywhere but Freecode's API.
  if (url.origin !== API_ORIGIN) {
    const fixed = new URL(DIRECT_BASE + "/messages")
    fixed.search = url.search
    url = fixed
  }

  // Always prefer the freshest credentials from magpie (auth.refresh may have
  // rotated the token since this loader ran).
  let current = fallbackAuth
  try {
    const latest = await getAuth()
    if (latest && latest.type === "oauth" && latest.access && latest.dpopJwk) current = latest
  } catch {}

  // Safety net only for this request: magpie's auth.refresh hook persists tokens.
  if (current?.expires && current.expires <= Date.now() + 30000 && current.refresh) {
    try {
      const t = await refreshAccessToken(current.refresh, current.dpopJwk, init?.signal)
      current = {
        ...current,
        access: t.access_token,
        refresh: t.refresh_token || current.refresh,
        expires: Date.now() + (Number(t.expires_in) || 3600) * 1000,
      }
    } catch (err) {
      if (isAbort(err, init)) throw err
      if (err?.invalidGrant) {
        return errorResponse(401, "Freecode 登录已失效，请重新登录（magpie plugin login freecode）。")
      }
    }
  }

  const method = String(init?.method ?? (isRequest ? input.method : "POST")).toUpperCase()
  const signal = init?.signal ?? (isRequest ? input.signal : undefined)
  const modelPost = method === "POST" && url.pathname === MODEL_POST_PATH

  const hasBody = method !== "GET" && method !== "HEAD"
  const rawBody = init?.body !== undefined ? init.body : isRequest && hasBody ? input.body : undefined
  const rawText = hasBody ? await readBodyText(rawBody) : undefined

  let parsedBody = null
  if (rawText !== undefined) {
    try {
      const parsed = JSON.parse(rawText)
      if (isPlainObject(parsed)) parsedBody = parsed
    } catch {}
  }
  if (parsedBody && typeof parsedBody.model === "string" && PUBLIC_TO_UPSTREAM_ID[parsedBody.model]) {
    parsedBody = { ...parsedBody, model: PUBLIC_TO_UPSTREAM_ID[parsedBody.model] }
  }

  async function sendOnce() {
    const proof = await dpopProof(current.dpopJwk, method, url.href, current.access)
    const headers = new Headers(init?.headers ?? (isRequest ? input.headers : undefined))
  headers.delete("x-api-key")
  headers.delete("authorization")
  headers.delete("host")
  headers.delete("content-length")
  headers.delete("content-encoding")
  headers.set("authorization", "DPoP " + current.access)
  headers.set("dpop", proof)
  headers.set("user-agent", RELAY_UA)
  headers.set("accept", "application/json")
  headers.set("x-freecode-surface", "desktop")
  headers.set("x-freecode-version", DESKTOP_VERSION)
  headers.set("x-freecode-platform", process.platform)
  headers.set("x-freecode-device-label", "Freecode desktop")
  headers.set("x-freecode-desktop-funded-catalog", "1")
  // Transport headers observed on official desktop requests (Chromium fetch profile).
  headers.set("accept-encoding", "identity")
  headers.set("accept-language", "zh-CN")
  headers.set("sec-fetch-site", "none")
  headers.set("sec-fetch-mode", "no-cors")
  headers.set("sec-fetch-dest", "empty")
  headers.set("priority", "u=4, i")
  if (current.installationId) headers.set("x-freecode-installation", current.installationId)
  const identity = await machineIdentityHeader()
  if (identity) headers.set("x-freecode-machine-identity", identity)

    // Per-conversation id and createdAt, stable across turns of the same conversation.
    const conv = conversationForBody(parsedBody, current)
    if (conv) {
      headers.set("x-freecode-conversation", conv.id)
      headers.set("x-freecode-conversation-created-at", String(conv.createdAt))
    } else {
      headers.delete("x-freecode-conversation")
      headers.delete("x-freecode-conversation-created-at")
    }

    // Resumable v2 state machine (mirrors official preparePayload + strictPreHeaderProbe).
    let outBody = parsedBody ? JSON.stringify(parsedBody) : rawText
    if (hasBody && outBody !== undefined && !headers.has("content-type")) headers.set("content-type", "application/json")

    if (modelPost) {
      headers.set("x-freecode-inference-progress", "1")
      headers.set("x-freecode-resumable", "1")

      const candidateV2 = serverSupportsResumeV2 && Boolean(parsedBody)
      let compressedBytes = null
      let attemptMeta
      if (candidateV2) {
        attemptMeta = { id: randomUUID(), protocol: 2, created_at_ms: Math.trunc(Date.now()) }
      }
      if (serverSupportsRequestGzip && parsedBody) {
        const payloadObj = attemptMeta ? { ...parsedBody, freecode_attempt: attemptMeta } : parsedBody
        const raw = Buffer.from(JSON.stringify(payloadObj), "utf8")
        if (raw.byteLength >= MODEL_POST_GZIP_THRESHOLD_BYTES) {
          const gz = gzipSync(raw, { level: 1 })
          if (gz.byteLength < raw.byteLength) compressedBytes = new Uint8Array(gz)
        }
      }
      const strictPreHeaderProbe = Boolean(candidateV2 && compressedBytes)
      if (strictPreHeaderProbe) {
        outBody = compressedBytes
        headers.set("content-encoding", "gzip")
        headers.set("x-freecode-resume-id", attemptMeta.id)
        headers.set("x-freecode-resume-protocol", "2")
        headers.set("x-freecode-resume-created-at", String(attemptMeta.created_at_ms))
      } else {
        headers.delete("x-freecode-resume-id")
        headers.delete("x-freecode-resume-protocol")
        headers.delete("x-freecode-resume-created-at")
      }
    }

    headers.delete("content-length")
    const request = new Request(url, {
      method,
      headers,
      ...(hasBody && outBody !== undefined ? { body: outBody } : {}),
      signal,
    })

    let response
    try {
      response = await fetch(request)
    } catch (err) {
      if (isAbort(err, signal)) throw err
      return errorResponse(503, "无法连接 Freecode API：" + (err?.message ?? String(err)))
    }

    // Capability negotiation from upstream response headers (official runtime.mjs rule).
    if (!response.redirected) {
      const resumeProtocol = response.headers.get("x-freecode-resume-protocol")
      const requestEncoding = response.headers.get("x-freecode-request-encoding")
      if (resumeProtocol === "2") {
        serverSupportsResumeV2 = true
        serverSupportsRequestGzip = true
      } else if (requestEncoding && requestEncoding.split(",").some((v) => v.trim().toLowerCase() === "gzip")) {
        serverSupportsRequestGzip = true
      }
    }

    if ((response.headers.get("content-type") || "").includes(INFERENCE_PROGRESS_TYPE)) {
      try {
        return await readInferenceProgress(response)
      } catch (err) {
        return errorResponse(502, "Freecode 推理进度流解析失败：" + (err?.message ?? String(err)))
      }
    }
    return response
  }

  let response = await sendOnce()
  // Official recovery: on device_verification_required, re-register the device via
  // get-session (with machine identity) and retry the inference once.
  if (response.status === 403) {
    const errText = await response.clone().text().catch(() => "")
    if (errText.includes("verify this device") || errText.includes("device_verification_required")) {
      const reg = await registerDeviceSession(current, signal)
      if (reg.ok) response = await sendOnce()
    }
  }
  return response
}

// ---------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------

export const FreecodeAuthPlugin = async (input, options) => ({
  config: async (cfg) => {
    const local = readLocal()
    const models = configModels(modelsFromConfig(local?.cfg))
    cfg.provider ??= {}
    cfg.provider[PROVIDER] ??= {
      name: "Freecode",
      npm: "@ai-sdk/anthropic",
      api: (local?.relayOrigin ?? FALLBACK_ORIGIN) + "/v1",
      models,
    }
  },

  auth: {
    provider: PROVIDER,
    methods: [
      {
        type: "oauth",
        label: "使用本机 Freecode 登录",
        async authorize() {
          const local = readLocal()
          if (!local) return { type: "failed", error: describeReadFailure() }
          return {
            method: "auto",
            instructions: "已读取本机 Freecode 桌面端的登录信息，无需操作。",
            async callback() {
              const cur = readLocal() ?? local
              let email, name
              try {
                const d = await desktopAccess()
                if (d) {
                  const r = await apiGet({ access: d.access, dpopJwk: d.dpopJwk }, "/api/workspace/bootstrap?firstTaskOnly=1")
                  if (r.ok) {
                    const b = await r.json()
                    email = b?.user?.email
                    name = b?.user?.name
                  }
                }
              } catch {}
              return {
                type: "success",
                key: cur.relayKey,
                metadata: {
                  relayOrigin: cur.relayOrigin,
                  source: "freecode-local-relay",
                  ...(email ? { email } : {}),
                  ...(name ? { name } : {}),
                },
              }
            },
          }
        },
      },
      {
        type: "oauth",
        label: "浏览器登录（设备码，无需安装 Freecode）",
        async authorize(inputs, opts) {
          const jwk = await generateDpopKey()
          let flow
          try {
            flow = await startDeviceCode(opts?.signal)
          } catch (err) {
            if (err?.name === "AbortError") return { type: "failed", error: "登录已取消" }
            return { type: "failed", error: err?.message ?? String(err) }
          }
          const deadline = Date.now() + flow.expiresInSeconds * 1000
          return {
            url: flow.verificationUriComplete,
            instructions: "在浏览器中打开上面的链接，确认设备码：" + flow.userCode,
            method: "auto",
            async callback(_code, opts) {
              const signal = opts?.signal
              while (Date.now() < deadline) {
                if (signal?.aborted) return { type: "failed", error: "登录已取消" }
                await new Promise((r) => setTimeout(r, flow.intervalSeconds * 1000))
                if (signal?.aborted) return { type: "failed", error: "登录已取消" }
                let res
                try {
                  res = await pollDeviceToken(flow.deviceCode, jwk, signal)
                } catch (err) {
                  if (err?.name === "AbortError") return { type: "failed", error: "登录已取消" }
                  continue
                }
                const body = res.body
                if (res.ok && body.access_token) {
                  const conv = newConversation()
                  const claims = jwtPayload(body.access_token)
                  const installationId = newInstallationId()
                  // Official clients register the device session via get-session right after sign-in.
                  const reg = await registerDeviceSession({
                    access: body.access_token,
                    dpopJwk: jwk,
                    installationId,
                  })
                  return {
                    type: "success",
                    refresh: body.refresh_token,
                    access: body.access_token,
                    expires: Date.now() + (Number(body.expires_in) || 3600) * 1000,
                    accountId: claims.sub || undefined,
                    dpopJwk: jwk,
                    installationId,
                    conversationId: conv.id,
                    conversationCreatedAt: conv.createdAt,
                    source: "freecode-device-code",
                    ...(reg.user?.email ? { metadata: { email: reg.user.email, name: reg.user.name } } : {}),
                  }
                }
                if (body?.error && body.error !== "authorization_pending" && body.error !== "slow_down") {
                  return { type: "failed", error: "设备码登录失败：" + String(body.error) }
                }
              }
              return { type: "failed", error: "设备码已过期，请重新登录" }
            },
          }
        },
      },
    ],

    async refresh(auth) {
      if (auth?.type !== "oauth" || !auth.refresh || !auth.dpopJwk) return
      try {
        const t = await refreshAccessToken(auth.refresh, auth.dpopJwk)
        return {
          access: t.access_token,
          refresh: t.refresh_token || auth.refresh,
          expires: Date.now() + (Number(t.expires_in) || 3600) * 1000,
        }
      } catch (err) {
        if (err?.invalidGrant) {
          throw Object.assign(new Error("Freecode 登录已失效，请重新登录"), { signIn: "expired" })
        }
        throw err
      }
    },

    async usage(getAuth, provider) {
      let auth
      try {
        auth = await getAuth()
      } catch {
        auth = undefined
      }
      try {
        if (ensureDirectAuth(auth)) {
          let out = await readAccountUsage(auth)
          if (out?._status === 401 && auth.refresh) {
            try {
              const t = await refreshAccessToken(auth.refresh, auth.dpopJwk)
              out = await readAccountUsage({ ...auth, access: t.access_token })
            } catch {}
          }
          return stripInternal(out)
        }
        // Relay (api) account: borrow the desktop app's session just to read usage.
        if (auth?.type === "api") {
          const d = await desktopAccess()
          if (d) return stripInternal(await readAccountUsage({ access: d.access, dpopJwk: d.dpopJwk }))
        }
        return undefined
      } catch (err) {
        return { error: "Freecode 用量查询失败：" + (err?.message ?? String(err)), windows: [] }
      }
    },

    loader: async (getAuth) => {
      let auth
      try {
        auth = await getAuth()
      } catch {
        auth = undefined
      }

      if (ensureDirectAuth(auth)) {
        return {
          baseURL: DIRECT_BASE,
          async fetch(requestInput, init) {
            return directFetch(requestInput, init, getAuth, auth)
          },
        }
      }

      const local = readLocal()
      const origin = local?.relayOrigin ?? FALLBACK_ORIGIN
      const fallback = {
        relayOrigin: normalizeOrigin(auth?.metadata?.relayOrigin) ?? origin,
        relayKey: auth?.key,
      }
      return {
        baseURL: origin + "/v1",
        async fetch(requestInput, init) {
          return relayFetch(requestInput, init, fallback)
        },
      }
    },
  },

  provider: {
    id: PROVIDER,
    async models(provider, { auth } = {}) {
      const local = readLocal()
      const models = ensureDirectAuth(auth)
        ? (await fetchFundedModels(auth)) ?? modelsFromConfig(local?.cfg)
        : modelsFromConfig(local?.cfg)
      const base = Object.values(provider?.models ?? {})[0] ?? {}
      const apiUrl = ensureDirectAuth(auth) ? DIRECT_BASE : (local?.relayOrigin ?? FALLBACK_ORIGIN) + "/v1"
      const apiBase = { ...(base.api ?? {}), url: apiUrl, npm: "@ai-sdk/anthropic" }
      const out = {}
      for (const [id, m] of Object.entries(models)) {
        const pub = UPSTREAM_TO_PUBLIC_ID[id] ?? id
        const makeEntry = (entryId, hidden) => {
          const entry = {
            ...base,
            id: entryId,
            name: m.name,
            limit: m.limit,
            api: { ...apiBase, id: entryId },
            capabilities: {
              ...(base.capabilities ?? {}),
              reasoning: m.reasoning,
              toolcall: m.tools,
              attachment: m.image,
              input: m.image ? { text: true, image: true } : { text: true },
              output: { text: true },
            },
          }
          if ("url" in base) entry.url = apiUrl
          if ("npm" in base) entry.npm = "@ai-sdk/anthropic"
          if (hidden) entry.disabled = true
          return entry
        }
        out[pub] = makeEntry(pub, false)
        if (pub !== id) out[id] = makeEntry(id, true)
      }
      return out
    },
  },
})

export const _internal = {
  configPath,
  relayFromConfig,
  readLocal,
  modelsFromConfig,
  isAbort,
  generateDpopKey,
  dpopProof,
  startDeviceCode,
  pollDeviceToken,
  refreshAccessToken,
  collectSnapshot,
  calculateMachineIdentity,
  encodeMachineIdentity,
  machineIdentityHeader,
  desktopAccess,
  readAccountUsage,
  fetchFundedModels,
}
