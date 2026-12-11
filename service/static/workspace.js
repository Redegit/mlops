const estimateForm = document.getElementById('estimate-form');
const estimateButton = estimateForm.querySelector('button');
const estimateResult = document.getElementById('estimate-result');
const estimateCaption = document.getElementById('estimate-caption');
const estimatePrice = document.getElementById('estimate-price');
const rubles = new Intl.NumberFormat('ru-RU', {
    style: 'currency', currency: 'RUB', maximumFractionDigits: 0,
});

const chatForm = document.getElementById('chat-form');
const chatInput = chatForm.elements.namedItem('question');
const chatButton = chatForm.querySelector('button');
const chatLog = document.getElementById('chat-log');
const chatClear = document.getElementById('chat-clear');
let chatRequest = null;

async function postJson(path, payload, signal) {
    const response = await apiFetch(path, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
        signal,
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data || data.status === 'error') {
        const message = typeof data?.data === 'string' ? data.data : 'Не удалось обработать запрос.';
        throw new Error(message);
    }
    return data;
}

function showEstimate(caption, price = '', error = false) {
    estimateCaption.textContent = caption;
    estimatePrice.textContent = price;
    estimateResult.classList.toggle('estimate-result--error', error);
    estimateResult.hidden = false;
}

estimateForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (estimateButton.disabled) return;

    estimateButton.disabled = true;
    showEstimate('Рассчитываем цену…');
    try {
        const result = await postJson('/api/numbers', Object.fromEntries(new FormData(estimateForm)));
        if (result.data > 0) {
            showEstimate('Примерная цена', rubles.format(result.data));
        } else {
            showEstimate('Модель вернула неположительную цену.', '', true);
        }
    } catch (error) {
        showEstimate(error.message, '', true);
    } finally {
        estimateButton.disabled = false;
    }
});

function appendMessage(text, modifier = '') {
    const message = document.createElement('div');
    message.className = 'chat-message';
    if (modifier) message.classList.add(modifier);
    const paragraph = document.createElement('p');
    paragraph.textContent = text;
    message.append(paragraph);
    chatLog.append(message);
    chatClear.disabled = false;
    chatLog.scrollTop = chatLog.scrollHeight;
    return message;
}

function renderSources(listings) {
    const sources = document.createElement('ol');
    sources.className = 'chat-sources';
    sources.setAttribute('aria-label', 'Найденные объявления');
    for (const listing of listings) {
        const item = document.createElement('li');
        const label = listing.address || 'Объявление';
        const url = URL.canParse(listing.source_url) ? new URL(listing.source_url) : null;
        if (url?.protocol === 'https:' && url.hostname === 'domclick.ru') {
            const link = document.createElement('a');
            link.href = url.href;
            link.textContent = label;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            item.append(link);
        } else {
            item.textContent = label;
        }
        const id = document.createElement('small');
        id.className = 'chat-source-id';
        id.textContent = ` (ID ${listing.listing_id})`;
        item.append(id);
        sources.append(item);
    }
    return sources;
}

function readChatHistory() {
    try {
        const turns = JSON.parse(sessionStorage.getItem(CHAT_HISTORY_KEY));
        return Array.isArray(turns) ? turns : [];
    } catch {
        return [];
    }
}

const chatHistory = readChatHistory();

function fillReply(reply, answer, listings) {
    reply.firstElementChild.textContent = answer;
    if (listings.length) reply.append(renderSources(listings));
}

for (const {question, answer, listings} of chatHistory) {
    appendMessage(question, 'chat-message--question');
    fillReply(appendMessage(''), answer, listings);
}
chatLog.scrollTop = chatLog.scrollHeight;

chatClear.addEventListener('click', () => {
    chatRequest?.abort();
    chatRequest = null;
    chatHistory.length = 0;
    sessionStorage.removeItem(CHAT_HISTORY_KEY);
    chatLog.replaceChildren();
    chatInput.value = '';
    chatButton.disabled = false;
    chatClear.disabled = true;
    chatInput.focus();
});

chatForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    const question = chatInput.value.trim();
    if (!question || chatButton.disabled) return;

    const request = new AbortController();
    chatRequest = request;
    chatButton.disabled = true;
    chatInput.value = '';
    appendMessage(question, 'chat-message--question');
    const reply = appendMessage('Ищем объявления…');
    try {
        const {answer, listings} = await postJson('/api/chat', {question}, request.signal);
        if (chatRequest !== request) return;
        fillReply(reply, answer, listings);
        chatHistory.push({question, answer, listings});
        try {
            sessionStorage.setItem(CHAT_HISTORY_KEY, JSON.stringify(chatHistory));
        } catch {
            // Переписка остаётся на странице, если хранилище недоступно или заполнено.
        }
    } catch (error) {
        if (chatRequest !== request) return;
        reply.firstElementChild.textContent = error.message;
        reply.classList.add('chat-message--error');
        if (!chatInput.value) chatInput.value = question;
    } finally {
        if (chatRequest === request) {
            chatRequest = null;
            chatButton.disabled = false;
            chatLog.scrollTop = chatLog.scrollHeight;
        }
    }
});
