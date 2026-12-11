const estimateForm = document.getElementById('estimate-form');
const estimateButton = estimateForm.querySelector('button');
const estimateResult = document.getElementById('estimate-result');
const estimateCaption = document.getElementById('estimate-caption');
const estimatePrice = document.getElementById('estimate-price');
const rubles = new Intl.NumberFormat('ru-RU', {
    style: 'currency', currency: 'RUB', maximumFractionDigits: 0,
});
const squareMeters = new Intl.NumberFormat('ru-RU', {maximumFractionDigits: 2});

const chatForm = document.getElementById('chat-form');
const chatInput = chatForm.elements.namedItem('question');
const chatThink = chatForm.elements.namedItem('think');
const chatButton = chatForm.querySelector('button');
const chatLog = document.getElementById('chat-log');
const chatEmpty = document.getElementById('chat-empty');
const chatClear = document.getElementById('chat-clear');
let chatRequest = null;
const markdown = window.markdownit?.({html: false, linkify: false})
    .disable(['link', 'autolink', 'image']);

function renderMarkdown(element, text) {
    if (markdown) {
        element.innerHTML = markdown.render(text);
    } else {
        element.textContent = text;
    }
}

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

async function streamChat(question, think, signal, onEvent) {
    const history = chatHistory.map(turn => ({
        user: turn.userContext ?? turn.question,
        assistant: turn.finalAnswer ?? turn.answer,
    }));
    const response = await apiFetch('/api/chat', {
        method: 'POST',
        headers: {'Content-Type': 'application/json', Accept: 'application/x-ndjson'},
        body: JSON.stringify({question, think, history}),
        signal,
    });
    if (!response.ok) {
        const error = await response.json().catch(() => null);
        throw new Error(error?.data || 'Не удалось получить ответ.');
    }
    if (!response.body) throw new Error('Поток ответа недоступен.');

    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    try {
        while (true) {
            const {done, value} = await reader.read();
            if (done) throw new Error('Соединение прервалось до конца ответа.');
            const lines = (buffer + value).split('\n');
            buffer = lines.pop();
            for (const line of lines) {
                if (!line) continue;
                const event = JSON.parse(line);
                if (event.type === 'error') throw new Error(event.text);
                if (event.type === 'done') return event;
                onEvent(event);
            }
        }
    } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
    }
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
    const isQuestion = modifier === 'chat-message--question';
    const content = document.createElement(isQuestion ? 'p' : 'div');
    if (isQuestion) {
        content.textContent = text;
    } else {
        content.className = 'chat-markdown';
        renderMarkdown(content, text);
    }
    message.append(content);
    chatLog.append(message);
    chatClear.disabled = false;
    chatLog.scrollTop = chatLog.scrollHeight;
    return message;
}

function renderListingPhoto(photoUrl) {
    const frame = document.createElement('div');
    frame.className = 'listing-card-photo';
    const placeholder = document.createElement('span');
    placeholder.textContent = 'Нет фото';
    frame.append(placeholder);

    const url = URL.canParse(photoUrl) ? new URL(photoUrl) : null;
    if (url?.protocol === 'https:' && url.hostname === 'img.dmclk.ru') {
        const image = document.createElement('img');
        image.alt = 'Фото из объявления';
        image.loading = 'lazy';
        image.referrerPolicy = 'no-referrer';
        image.addEventListener('load', () => { placeholder.hidden = true; }, {once: true});
        image.addEventListener('error', () => image.remove(), {once: true});
        image.src = url.href;
        frame.append(image);
    }
    return frame;
}

function renderListings(listings) {
    const sources = document.createElement('ol');
    sources.className = 'listing-grid';
    sources.setAttribute('role', 'list');
    sources.setAttribute('aria-label', 'Найденные объявления');
    for (const listing of listings) {
        const item = document.createElement('li');
        const url = URL.canParse(listing.source_url) ? new URL(listing.source_url) : null;
        const canOpen = url?.protocol === 'https:' && url.hostname === 'domclick.ru';
        const card = document.createElement(canOpen ? 'a' : 'div');
        card.className = 'ui-panel listing-card ui-focus';
        if (canOpen) {
            card.href = url.href;
            card.target = '_blank';
            card.rel = 'noopener noreferrer';
        }

        const body = document.createElement('div');
        body.className = 'listing-card-body';

        const title = listing.rooms === 0 ? 'Студия'
            : Number.isInteger(listing.rooms) ? `${listing.rooms}-комнатная квартира` : 'Квартира';
        const titleParts = [title];
        if (Number.isFinite(listing.area)) titleParts.push(`${squareMeters.format(listing.area)} м²`);
        if (Number.isInteger(listing.floor) && Number.isInteger(listing.total_floors)) {
            titleParts.push(`${listing.floor}/${listing.total_floors} эт.`);
        }
        const titleElement = document.createElement('div');
        titleElement.className = 'listing-card-title';
        for (const part of titleParts) {
            const span = document.createElement('span');
            span.textContent = part;
            titleElement.append(span);
        }
        body.append(titleElement);

        if (listing.address) {
            const address = document.createElement('p');
            address.className = 'listing-card-address';
            address.textContent = listing.address;
            body.append(address);
        }

        if (listing.metro) {
            const metro = document.createElement('p');
            metro.className = 'listing-card-details listing-card-metro';
            const time = Number.isInteger(listing.metro_minutes) ? ` · ${listing.metro_minutes} мин.` : '';
            metro.textContent = `м. ${listing.metro}${time}`;
            body.append(metro);
        }

        const cost = document.createElement('div');
        cost.className = 'listing-card-cost';
        if (Number.isFinite(listing.price)) {
            const price = document.createElement('strong');
            price.className = 'listing-card-price';
            price.textContent = rubles.format(listing.price);
            cost.append(price);
        }
        if (Number.isFinite(listing.price_per_m2)) {
            const unitPrice = document.createElement('span');
            unitPrice.className = 'listing-card-unit-price';
            unitPrice.textContent = `${rubles.format(listing.price_per_m2)}/м²`;
            cost.append(unitPrice);
        }
        card.append(renderListingPhoto(listing.photo_url), body, cost);
        item.append(card);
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
const savedActionLabels = {rag: 'Поиск объявлений', reasoning: 'Размышление'};

function showAction(container, {id, label, status, text}) {
    let panel = [...container.children].find(child => child.dataset.action === id);
    if (!panel) {
        panel = document.createElement('details');
        panel.className = 'chat-action';
        panel.dataset.action = id;
        const summary = document.createElement('summary');
        const title = document.createElement('span');
        title.className = 'chat-action-title';
        summary.append(title);
        const content = document.createElement(id === 'reasoning' ? 'div' : 'pre');
        content.tabIndex = 0;
        content.hidden = true;
        content.className = 'chat-action-content';
        if (id === 'reasoning') content.classList.add('chat-markdown');
        summary.addEventListener('click', event => {
            if (content.hidden) event.preventDefault();
        });
        panel.append(summary, content);
        container.append(panel);
    }
    const heading = id === 'rag' ? savedActionLabels.rag : (label || savedActionLabels[id] || id);
    const summary = panel.firstElementChild;
    const title = summary.firstElementChild;
    title.textContent = heading;
    if (id === 'reasoning' && status === 'running') title.textContent += '…';
    if (status === 'error') title.textContent += ' · прервано';

    const content = panel.lastElementChild;
    const hasContent = Boolean(text?.trim());
    const firstContent = hasContent && content.hidden;
    panel.dataset.status = status;
    summary.setAttribute('aria-disabled', String(!hasContent));
    content.hidden = !hasContent;
    if (!hasContent) return;

    const follow = content.scrollHeight - content.clientHeight - content.scrollTop < 8;
    if (id === 'reasoning') {
        renderMarkdown(content, text);
        if (firstContent && status === 'running') panel.open = true;
    } else {
        content.textContent = text;
    }
    if (panel.open && follow) content.scrollTop = content.scrollHeight;
}

function addActions(reply) {
    const container = document.createElement('div');
    container.className = 'chat-actions';
    reply.before(container);
    return container;
}

function fillReply(reply, answer, listings) {
    renderMarkdown(reply.firstElementChild, answer);
    if (listings.length) reply.after(renderListings(listings));
}

for (const {question, answer, listings, actions = []} of chatHistory) {
    appendMessage(question, 'chat-message--question');
    const reply = appendMessage('');
    if (actions.length) {
        const container = addActions(reply);
        for (const action of actions) showAction(container, action);
    }
    fillReply(reply, answer, listings);
}
chatLog.scrollTop = chatLog.scrollHeight;

function resizeChatInput() {
    chatForm.classList.remove('chat-composer--expanded');
    chatInput.style.height = '0px';
    const lineHeight = chatInput.clientHeight;
    if (chatInput.scrollHeight <= lineHeight) {
        chatInput.style.height = '';
        return;
    }

    chatForm.classList.add('chat-composer--expanded');
    chatInput.style.height = `${Math.max(chatInput.scrollHeight, lineHeight * 2)}px`;
}

chatInput.addEventListener('input', resizeChatInput);
chatInput.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (!chatButton.disabled) chatForm.requestSubmit();
});

chatInput.addEventListener('wheel', (event) => {
    if (!event.cancelable || event.ctrlKey || event.shiftKey || !event.deltaY) return;
    if (document.activeElement !== chatInput || chatInput.scrollHeight <= chatInput.clientHeight) return;

    let delta = event.deltaY;
    if (event.deltaMode === WheelEvent.DOM_DELTA_LINE) {
        delta *= parseFloat(getComputedStyle(chatInput).lineHeight);
    } else if (event.deltaMode === WheelEvent.DOM_DELTA_PAGE) {
        delta *= chatInput.clientHeight;
    }
    const previous = chatInput.scrollTop;
    chatInput.scrollTop += delta;
    if (chatInput.scrollTop !== previous) event.preventDefault();
}, {passive: false});

let composerWidth;
new ResizeObserver(([entry]) => {
    if (entry.contentRect.width === composerWidth) return;
    composerWidth = entry.contentRect.width;
    resizeChatInput();
}).observe(chatForm);

chatClear.addEventListener('click', () => {
    chatRequest?.abort();
    chatRequest = null;
    chatHistory.length = 0;
    sessionStorage.removeItem(CHAT_HISTORY_KEY);
    chatLog.replaceChildren(chatEmpty);
    chatInput.value = '';
    resizeChatInput();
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
    resizeChatInput();
    appendMessage(question, 'chat-message--question');
    const reply = appendMessage('');
    reply.hidden = true;
    const container = addActions(reply);
    const actions = new Map();
    const pendingAction = document.createElement('div');
    pendingAction.className = 'chat-action';
    pendingAction.dataset.status = 'running';
    pendingAction.setAttribute('role', 'status');
    const pendingTitle = document.createElement('span');
    pendingTitle.className = 'chat-action-title';
    pendingTitle.textContent = 'Анализирую';
    pendingAction.append(pendingTitle);
    container.append(pendingAction);
    chatLog.scrollTop = chatLog.scrollHeight;
    let partial = '';
    try {
        const {listings, truncated, user_context: userContext} = await streamChat(question, chatThink.checked, request.signal, (event) => {
            if (chatRequest !== request) return;
            const follow = chatLog.scrollHeight - chatLog.clientHeight - chatLog.scrollTop < 32;
            const isTemporaryAction = event.type === 'action' && (event.action_id === 'intent' || event.action_id === 'reply');
            if (!isTemporaryAction || event.status !== 'running') pendingAction.remove();
            if (isTemporaryAction) {
                if (event.status === 'running') {
                    pendingTitle.textContent = event.label;
                    if (!pendingAction.isConnected) container.append(pendingAction);
                }
            } else if (event.type === 'answer') {
                if (!partial) container.querySelector('[data-action="reasoning"]')?.removeAttribute('open');
                partial += event.text;
                reply.hidden = false;
                renderMarkdown(reply.firstElementChild, partial);
            } else if (event.type === 'action' || actions.has(event.action_id)) {
                const id = event.action_id;
                const action = actions.get(id) || {id, status: 'running', text: ''};
                if (event.type === 'action') {
                    action.status = event.status;
                    action.label = event.label;
                }
                if (event.type === 'action_content') {
                    action.text = typeof event.content === 'string' ? event.content : JSON.stringify(event.content, null, 2);
                }
                if (event.type === 'action_delta') action.text += event.text;
                actions.set(id, action);
                showAction(container, action);
            }
            if (follow) chatLog.scrollTop = chatLog.scrollHeight;
        });
        if (chatRequest !== request) return;
        const follow = chatLog.scrollHeight - chatLog.clientHeight - chatLog.scrollTop < 32;
        const warning = truncated ? 'Генерация остановилась на лимите токенов.' : '';
        const replyText = [partial, warning].filter(Boolean).join('\n\n');
        reply.hidden = !replyText;
        fillReply(reply, replyText, listings);
        if (follow) chatLog.scrollTop = chatLog.scrollHeight;
        chatHistory.push({question, answer: replyText, userContext, finalAnswer: partial, listings, actions: [...actions.values()]});
        try {
            sessionStorage.setItem(CHAT_HISTORY_KEY, JSON.stringify(chatHistory));
        } catch {
            // Переписка остаётся на странице, если хранилище недоступно или заполнено.
        }
    } catch (error) {
        if (chatRequest !== request) return;
        for (const action of actions.values()) {
            if (action.status === 'running') showAction(container, {...action, status: 'error'});
        }
        reply.hidden = false;
        renderMarkdown(reply.firstElementChild, partial);
        const message = document.createElement('p');
        message.textContent = error.message;
        reply.firstElementChild.append(message);
        reply.classList.add('chat-message--error');
        if (!chatInput.value) {
            chatInput.value = question;
            resizeChatInput();
        }
    } finally {
        pendingAction.remove();
        if (chatRequest === request) {
            chatRequest = null;
            chatButton.disabled = false;
        }
    }
});
