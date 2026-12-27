const base = "/api/v1";
const reasons = {
  "Invalid email or password": "Проверьте email и пароль.",
  "Email is already registered": "Аккаунт с таким email уже существует.",
  "Organization slug is already used": "Этот адрес занят. Укажите другой.",
  "File is too large": "Размер файла превышает 32 МБ.",
  "Unsupported file format": "Этот формат файла не поддерживается.",
  "File content does not match its format": "Содержимое файла не соответствует его расширению.",
  "File is empty": "Выберите непустой файл.",
  "Could not read the voice recording": "Не удалось прочитать запись. Попробуйте записать вопрос снова.",
  "Speech not recognized": "Речь не распознана. Попробуйте сказать вопрос ещё раз.",
  "Unsupported voice format": "Формат записи этого браузера не поддерживается.",
  "Voice recording is too large": "Запись получилась слишком большой. Попробуйте сказать вопрос короче.",
  "Voice recording exceeds 20 seconds": "Вопрос должен занимать не больше 20 секунд.",
  "Voice recognition unavailable": "Распознавание речи сейчас недоступно. Вопрос можно ввести вручную.",
};

export class ApiError extends Error {
  constructor(status, detail) {
    super(reasons[detail] || {
      0: "Нет связи с сервером. Проверьте подключение.",
      401: "Сессия истекла. Войдите снова.",
      403: "У вашей роли нет доступа к этому действию.",
      404: "Запись не найдена или больше недоступна.",
      409: "Возник конфликт данных. Проверьте введённые значения.",
      422: "Проверьте выделенные поля.",
      429: "Слишком много запросов. Повторите позже.",
    }[status] || "Сервер не смог выполнить запрос. Повторите позже.");
    this.status = status;
    this.fields = Array.isArray(detail) ? detail : [];
  }

  get uncertain() {
    return this.status === 0 || this.status >= 500;
  }
}

async function send(path, { method = "GET", body, signal, token, keepalive, output } = {}) {
  const multipart = body instanceof FormData;
  let response;
  try {
    response = await fetch(base + path, {
      method, signal, keepalive, cache: "no-store",
      headers: {
        ...(body !== undefined && !multipart ? { "Content-Type": "application/json" } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: body === undefined || multipart ? body : JSON.stringify(body),
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(0);
  }

  if (response.status === 204) return null;
  let data;
  try {
    data = response.ok && output === "blob" ? await response.blob() : await response.json();
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(response.ok ? 502 : response.status);
  }
  if (!response.ok) throw new ApiError(response.status, data.detail);
  return data;
}

export function createApi(onExpired) {
  const key = "yogaos.session";
  let tokens;
  let lifetime = new AbortController();
  let refreshing;

  try {
    tokens = JSON.parse(sessionStorage.getItem(key) || "null");
  } catch {
    tokens = null;
  }
  const legacyToken = localStorage.getItem("yogaos_token");
  if (!tokens && legacyToken) tokens = { access_token: legacyToken };
  localStorage.removeItem("yogaos_token");
  localStorage.removeItem("yogaos_organization");

  function storeTokens(pair) {
    tokens = pair;
    if (pair) sessionStorage.setItem(key, JSON.stringify(pair));
    else sessionStorage.removeItem(key);
  }

  function clear() {
    lifetime.abort();
    lifetime = new AbortController();
    refreshing = undefined;
    storeTokens(null);
  }

  function expire() {
    clear();
    onExpired();
  }

  async function renew(sessionSignal) {
    if (!tokens?.refresh_token) {
      expire();
      throw new ApiError(401);
    }
    if (!refreshing) {
      const current = send("/auth/refresh", {
        method: "POST", body: { refresh_token: tokens.refresh_token }, signal: sessionSignal,
      }).then((pair) => {
        sessionSignal.throwIfAborted();
        storeTokens(pair);
      }).catch((error) => {
        if (error.status === 401 && !sessionSignal.aborted) expire();
        throw error;
      }).finally(() => {
        if (refreshing === current) refreshing = undefined;
      });
      refreshing = current;
    }
    await refreshing;
  }

  return {
    get signedIn() { return Boolean(tokens?.access_token); },
    async authenticate(mode, body, signal) {
      const pair = await send(`/auth/${mode}`, { method: "POST", body, signal });
      signal.throwIfAborted();
      clear();
      storeTokens(pair);
    },
    async request(path, options = {}) {
      const sessionSignal = lifetime.signal;
      const signal = options.signal ? AbortSignal.any([options.signal, sessionSignal]) : sessionSignal;
      const token = tokens?.access_token;
      try {
        return await send(path, { ...options, signal, token });
      } catch (error) {
        if (error.status !== 401) throw error;
        signal.throwIfAborted();
        if (token === tokens?.access_token) await renew(sessionSignal);
        signal.throwIfAborted();
        try {
          return await send(path, { ...options, signal, token: tokens?.access_token });
        } catch (retryError) {
          if (retryError.status === 401 && !signal.aborted) expire();
          throw retryError;
        }
      }
    },
    logout() {
      const token = tokens?.access_token;
      clear();
      if (token) void send("/auth/logout", { method: "POST", token, keepalive: true }).catch(() => {});
    },
  };
}
