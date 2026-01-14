/**
 * LLM & RAG Educational Demo - Frontend Application
 */

// Debounce utility
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// DOM Elements
const elements = {
    // Tokenizer
    tokenizerInput: document.getElementById('tokenizer-input'),
    charCount: document.getElementById('char-count'),
    tokenCount: document.getElementById('token-count'),
    tokenBreakdown: document.getElementById('token-breakdown'),

    // Generation
    generateInput: document.getElementById('generate-input'),
    temperatureSlider: document.getElementById('temperature-slider'),
    tempValue: document.getElementById('temp-value'),
    topPSlider: document.getElementById('top-p-slider'),
    topPValue: document.getElementById('top-p-value'),
    generateBtn: document.getElementById('generate-btn'),
    generationOutput: document.getElementById('generation-output'),
    inputTokens: document.getElementById('input-tokens'),
    generatedTokens: document.getElementById('generated-tokens'),
    responseText: document.getElementById('response-text'),

    // Upload
    dropZone: document.getElementById('drop-zone'),
    fileInput: document.getElementById('file-input'),
    browseBtn: document.getElementById('browse-btn'),
    uploadProgress: document.getElementById('upload-progress'),
    uploadStatus: document.getElementById('upload-status'),
    documentList: document.getElementById('document-list'),
    clearAllBtn: document.getElementById('clear-all-btn'),

    // Search
    searchInput: document.getElementById('search-input'),
    ragMode: document.getElementById('rag-mode'),
    searchBtn: document.getElementById('search-btn'),
    resultsSection: document.getElementById('results-section'),
    retrievedChunks: document.getElementById('retrieved-chunks'),
    chunksList: document.getElementById('chunks-list'),
    ragAnswer: document.getElementById('rag-answer'),
    answerContent: document.getElementById('answer-content')
};

// ==================== Tokenizer ====================

async function tokenize(text) {
    if (!text.trim()) {
        elements.charCount.textContent = '0 characters';
        elements.tokenCount.textContent = '0 tokens';
        elements.tokenBreakdown.innerHTML = '<p class="empty-state">Tokens will appear here...</p>';
        return;
    }

    try {
        const response = await fetch('/api/tokenize', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });

        const data = await response.json();

        elements.charCount.textContent = `${data.original_length} characters`;
        elements.tokenCount.textContent = `${data.token_count} tokens`;

        // Render token breakdown
        if (data.breakdown.length > 0) {
            const tokensHtml = data.breakdown.map(token =>
                `<span class="token" title="Token ID: ${token.id}">${escapeHtml(token.display)}</span>`
            ).join('');
            elements.tokenBreakdown.innerHTML = tokensHtml;
        } else {
            elements.tokenBreakdown.innerHTML = '<p class="empty-state">Tokens will appear here...</p>';
        }
    } catch (error) {
        console.error('Tokenization error:', error);
    }
}

// Debounced tokenizer
const debouncedTokenize = debounce(tokenize, 300);

elements.tokenizerInput.addEventListener('input', (e) => {
    debouncedTokenize(e.target.value);
});

// ==================== Next Token Prediction ====================

// Temperature slider
elements.temperatureSlider.addEventListener('input', (e) => {
    elements.tempValue.textContent = e.target.value;
});

// Top-p slider
elements.topPSlider.addEventListener('input', (e) => {
    elements.topPValue.textContent = e.target.value;
});

// Generate button
elements.generateBtn.addEventListener('click', performGeneration);

elements.generateInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        performGeneration();
    }
});

// Example prompts
document.querySelectorAll('.example-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        const prompt = btn.dataset.prompt;
        elements.generateInput.value = prompt;
        performGeneration();
    });
});

async function performGeneration() {
    const prompt = elements.generateInput.value.trim();
    if (!prompt) return;

    const temperature = parseFloat(elements.temperatureSlider.value);
    const top_p = parseFloat(elements.topPSlider.value);

    elements.generateBtn.disabled = true;
    elements.generateBtn.textContent = 'Generating...';
    elements.generationOutput.classList.remove('hidden');
    elements.inputTokens.innerHTML = '<p class="empty-state">Tokenizing input...</p>';
    elements.generatedTokens.innerHTML = '';
    elements.responseText.innerHTML = '<span class="streaming-cursor"></span>';

    try {
        const response = await fetch('/api/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt, temperature, top_p, max_tokens: 150 })
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        let fullResponse = prompt;

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            const chunk = decoder.decode(value);
            const lines = chunk.split('\n').filter(line => line.trim());

            for (const line of lines) {
                try {
                    const data = JSON.parse(line);

                    if (data.type === 'input_tokens') {
                        renderInputTokens(data.tokens);
                    } else if (data.type === 'token') {
                        fullResponse += data.token;
                        appendGeneratedToken(data);
                        elements.responseText.innerHTML = escapeHtml(fullResponse) + '<span class="streaming-cursor"></span>';
                    } else if (data.type === 'done') {
                        elements.responseText.innerHTML = escapeHtml(fullResponse);
                    } else if (data.error) {
                        elements.generatedTokens.innerHTML = `<p class="empty-state">${data.error}</p>`;
                    }
                } catch (e) {
                    // Ignore JSON parse errors for incomplete chunks
                }
            }
        }
    } catch (error) {
        console.error('Generation error:', error);
        elements.generatedTokens.innerHTML = `<p class="empty-state">Error: ${error.message}</p>`;
    } finally {
        elements.generateBtn.disabled = false;
        elements.generateBtn.textContent = 'Generate';
    }
}

function renderInputTokens(tokens) {
    if (tokens.length === 0) {
        elements.inputTokens.innerHTML = '<p class="empty-state">No tokens</p>';
        return;
    }

    const tokensHtml = tokens.map(token =>
        `<span class="token" title="Token ID: ${token.id}">${escapeHtml(token.display)}</span>`
    ).join('');
    elements.inputTokens.innerHTML = tokensHtml;
}

function appendGeneratedToken(data) {
    const prob = data.probability;
    let probClass = '';
    if (prob < 30) {
        probClass = 'very-low-confidence';
    } else if (prob < 60) {
        probClass = 'low-confidence';
    }

    // Build alternatives HTML
    let alternativesHtml = '';
    if (data.alternatives && data.alternatives.length > 0) {
        const altItems = data.alternatives.map((alt, idx) => {
            const isChosen = alt.token === data.token;
            return `
                <div class="alternative-item ${isChosen ? 'chosen' : ''}">
                    <span class="alt-token">${escapeHtml(alt.token)}</span>
                    <span class="alt-prob">${alt.probability}%</span>
                </div>
            `;
        }).join('');

        alternativesHtml = `
            <div class="alternatives">
                <div class="alternatives-title">Top alternatives:</div>
                ${altItems}
            </div>
        `;
    }

    const tokenHtml = `
        <div class="generated-token">
            <span class="token-text">${escapeHtml(data.token)}</span>
            <span class="token-prob ${probClass}">${prob}%</span>
            ${alternativesHtml}
        </div>
    `;

    elements.generatedTokens.insertAdjacentHTML('beforeend', tokenHtml);
}

// ==================== Document Upload ====================

// Drag and drop handlers
elements.dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.dropZone.classList.add('drag-over');
});

elements.dropZone.addEventListener('dragleave', () => {
    elements.dropZone.classList.remove('drag-over');
});

elements.dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.dropZone.classList.remove('drag-over');
    const files = Array.from(e.dataTransfer.files);
    handleFiles(files);
});

elements.browseBtn.addEventListener('click', () => {
    elements.fileInput.click();
});

elements.fileInput.addEventListener('change', (e) => {
    const files = Array.from(e.target.files);
    handleFiles(files);
    e.target.value = ''; // Reset for next selection
});

async function handleFiles(files) {
    const validExtensions = ['.txt', '.pdf', '.md'];
    const validFiles = files.filter(file =>
        validExtensions.some(ext => file.name.toLowerCase().endsWith(ext))
    );

    if (validFiles.length === 0) {
        alert('Please upload .txt, .pdf, or .md files only.');
        return;
    }

    for (const file of validFiles) {
        await uploadFile(file);
    }

    await loadDocuments();
}

async function uploadFile(file) {
    elements.uploadProgress.classList.remove('hidden');
    elements.uploadStatus.textContent = `Uploading ${file.name}...`;

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Upload failed');
        }

        const data = await response.json();
        elements.uploadStatus.textContent = `${file.name}: ${data.chunk_count} chunks embedded`;

        // Keep status visible briefly then hide
        setTimeout(() => {
            elements.uploadProgress.classList.add('hidden');
        }, 2000);

    } catch (error) {
        elements.uploadStatus.textContent = `Error: ${error.message}`;
        setTimeout(() => {
            elements.uploadProgress.classList.add('hidden');
        }, 3000);
    }
}

async function loadDocuments() {
    try {
        const response = await fetch('/api/documents');
        const data = await response.json();

        if (data.documents.length === 0) {
            elements.documentList.innerHTML = '';
            elements.clearAllBtn.classList.add('hidden');
            return;
        }

        elements.documentList.innerHTML = data.documents.map(doc => `
            <div class="document-item">
                <div class="document-info">
                    <span class="document-name">${escapeHtml(doc.filename)}</span>
                    <span class="document-meta">${doc.chunks.length} chunks, ${doc.total_tokens} tokens</span>
                </div>
            </div>
        `).join('');

        elements.clearAllBtn.classList.remove('hidden');

    } catch (error) {
        console.error('Error loading documents:', error);
    }
}

elements.clearAllBtn.addEventListener('click', async () => {
    if (!confirm('Clear all uploaded documents?')) return;

    try {
        await fetch('/api/documents', { method: 'DELETE' });
        await loadDocuments();

        // Clear results
        elements.resultsSection.classList.add('hidden');
        elements.chunksList.innerHTML = '';
        elements.answerContent.innerHTML = '';

    } catch (error) {
        console.error('Error clearing documents:', error);
    }
});

// ==================== Search & RAG ====================

elements.searchBtn.addEventListener('click', performSearch);

elements.searchInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        performSearch();
    }
});

async function performSearch() {
    const query = elements.searchInput.value.trim();
    if (!query) return;

    const isRagMode = elements.ragMode.checked;

    elements.searchBtn.disabled = true;
    elements.searchBtn.textContent = 'Searching...';
    elements.resultsSection.classList.remove('hidden');
    elements.chunksList.innerHTML = '<p class="empty-state">Searching...</p>';

    if (isRagMode) {
        elements.ragAnswer.classList.remove('hidden');
        elements.answerContent.innerHTML = '<span class="streaming-cursor"></span>';
    } else {
        elements.ragAnswer.classList.add('hidden');
    }

    try {
        if (isRagMode) {
            await performRAG(query);
        } else {
            await performSemanticSearch(query);
        }
    } catch (error) {
        console.error('Search error:', error);
        elements.chunksList.innerHTML = `<p class="empty-state">Error: ${error.message}</p>`;
    } finally {
        elements.searchBtn.disabled = false;
        elements.searchBtn.textContent = 'Search';
    }
}

async function performSemanticSearch(query) {
    const response = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: 3 })
    });

    const data = await response.json();

    if (data.results.length === 0) {
        elements.chunksList.innerHTML = '<p class="empty-state">No results found. Try uploading some documents first.</p>';
        return;
    }

    renderChunks(data.results);
}

async function performRAG(query) {
    const response = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: 3 })
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();

    let answerText = '';
    let chunksRendered = false;

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split('\n').filter(line => line.trim());

        for (const line of lines) {
            try {
                const data = JSON.parse(line);

                if (data.type === 'chunks') {
                    renderChunks(data.chunks);
                    chunksRendered = true;
                } else if (data.type === 'token') {
                    answerText += data.content;
                    elements.answerContent.innerHTML = formatAnswer(answerText) + '<span class="streaming-cursor"></span>';
                } else if (data.type === 'done') {
                    elements.answerContent.innerHTML = formatAnswer(answerText);
                } else if (data.error) {
                    elements.chunksList.innerHTML = `<p class="empty-state">${data.error}</p>`;
                    elements.ragAnswer.classList.add('hidden');
                }
            } catch (e) {
                // Ignore JSON parse errors for incomplete chunks
            }
        }
    }
}

function renderChunks(chunks) {
    if (chunks.length === 0) {
        elements.chunksList.innerHTML = '<p class="empty-state">No relevant chunks found.</p>';
        return;
    }

    elements.chunksList.innerHTML = chunks.map((chunk, index) => `
        <div class="chunk-item">
            <div class="chunk-header">
                <span class="chunk-source">Chunk ${index + 1} from ${escapeHtml(chunk.metadata.filename)}</span>
                <span class="chunk-similarity">${chunk.similarity}% match</span>
            </div>
            <div class="chunk-text">${escapeHtml(chunk.text)}</div>
        </div>
    `).join('');
}

function formatAnswer(text) {
    // Basic formatting: convert [Chunk N] references to styled spans
    return escapeHtml(text).replace(
        /\[Chunk (\d+)\]/g,
        '<strong style="color: var(--color-accent)">[Chunk $1]</strong>'
    );
}

// ==================== Utilities ====================

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// ==================== Initialization ====================

// Load documents on page load
document.addEventListener('DOMContentLoaded', () => {
    loadDocuments();
});
