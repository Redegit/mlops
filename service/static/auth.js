const TOKEN_KEY = 'appToken';
const CHAT_HISTORY_KEY = 'chatHistory';

function showLogin() {
    localStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(CHAT_HISTORY_KEY);
    const target = new URL('/login', window.location.origin);
    target.searchParams.set('next', window.location.pathname);
    window.location.replace(target);
}

function requireAuthorization() {
    if (!localStorage.getItem(TOKEN_KEY)) {
        showLogin();
    }
}

function fetchWithToken(path, token, options = {}) {
    const url = new URL(path, window.location.origin);
    if (url.origin !== window.location.origin || !url.pathname.startsWith('/api/')) {
        throw new Error('Неверный адрес запроса.');
    }
    const headers = new Headers(options.headers);
    headers.set('Authorization', `Bearer ${token}`);
    return fetch(url, {...options, headers, redirect: 'error', cache: 'no-store'});
}

async function apiFetch(path, options = {}) {
    const token = localStorage.getItem(TOKEN_KEY);
    if (!token) {
        showLogin();
        throw new Error('Войдите в приложение.');
    }
    const response = await fetchWithToken(path, token, options);
    if (response.status === 401) {
        if (localStorage.getItem(TOKEN_KEY) === token) {
            showLogin();
        }
        throw new Error('Токен отклонён.');
    }
    return response;
}

document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('logout')?.addEventListener('click', showLogin);
});
