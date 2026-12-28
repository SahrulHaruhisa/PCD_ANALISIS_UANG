const previewImage = document.getElementById('previewImage');
const placeholder = document.getElementById('uploadPlaceholder');
const scanFrame = document.getElementById('scanFrame');
const imageUpload = document.getElementById('imageUpload');
const scanButton = document.getElementById('scanButton');
const resultContent = document.getElementById('resultContent');
const confidenceCard = document.getElementById('confidenceCard');
const confidenceText = document.getElementById('confidenceText');
const confidenceBar = document.getElementById('confidenceBar');
const toast = document.getElementById('toast');
const dropZone = document.getElementById('dropZone');
const historyList = document.getElementById('historyList');
const clearHistory = document.getElementById('clearHistory');

const NOMINAL_VALUES = { '1k': 1000, '2k': 2000, '5k': 5000, '10k': 10000, '20k': 20000, '50k': 50000, '100k': 100000 };
const FALLBACK_IDR_PER_USD = 18400;
const usdFormatter = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' });
const numberFormatter = new Intl.NumberFormat('id-ID');

let pendingBlob = null;
let idrPerUsd = FALLBACK_IDR_PER_USD;
let history = JSON.parse(localStorage.getItem('rupiahHistory') || '[]');

async function loadUsdRate() {
    try {
        const response = await fetch('/api/rate');
        if (!response.ok) throw new Error('Kurs tidak tersedia');

        const data = await response.json();
        if (data.status === 'success' && Number.isFinite(data.idrPerUsd) && data.idrPerUsd > 0) {
            idrPerUsd = data.idrPerUsd;
        }
    } catch (error) {
        
    }
}

const usdRateReady = loadUsdRate();

function showToast(message) {
    toast.textContent = message;
    toast.classList.add('show');
    window.setTimeout(() => toast.classList.remove('show'), 2600);
}

function formatNominal(code) {
    const value = NOMINAL_VALUES[code];
    return value ? `Rp ${numberFormatter.format(value)}` : `Rp ${code}`;
}

function formatUsd(rupiahAmount) {
    return usdFormatter.format(rupiahAmount / idrPerUsd);
}

function setPreview(blob, previewUrl) {
    pendingBlob = blob;
    previewImage.src = previewUrl;
    previewImage.style.display = 'block';
    placeholder.style.display = 'none';
    scanFrame.hidden = false;
    scanButton.disabled = false;
}

async function runPrediction() {
    const blob = pendingBlob;

    if (!blob) {
        showToast('Unggah gambar terlebih dahulu');
        return;
    }

    scanButton.disabled = true;
    confidenceCard.hidden = true;
    resultContent.innerHTML = '<div class="loading-result"><div class="spinner"></div><strong>Sedang menganalisis citra...</strong></div>';

    const formData = new FormData();
    formData.append('image', blob, 'rupiah.jpg');

    try {
        const response = await fetch('/api/predict', { method: 'POST', body: formData });
        const data = await response.json();

        if (!response.ok || data.status !== 'success') {
            throw new Error(data.message || 'Prediksi gagal');
        }

        await usdRateReady;
        showResult(data);
    } catch (error) {
        resultContent.innerHTML = '<div class="empty-result"><h2>Gagal memproses</h2><p>' + error.message + '</p></div>';
        showToast(error.message);
    } finally {
        scanButton.disabled = false;
    }
}

function showResult(data) {
    const percent = data.confidencePercent;
    const uncertain = percent < 80;
    const rupiahAmount = NOMINAL_VALUES[data.nominal];
    const conversionHtml = rupiahAmount ? `
            <p class="dollar-value">≈ ${formatUsd(rupiahAmount)}</p>
            <p class="rate-note">Perkiraan kurs: Rp ${numberFormatter.format(Math.round(idrPerUsd))} = $1</p>` : '';

    resultContent.innerHTML = `
        <div class="nominal-result">
            <p class="nominal-label">Nominal terdeteksi</p>
            <h2 class="nominal-value">${formatNominal(data.nominal)}</h2>${conversionHtml}
            <span class="nominal-badge ${uncertain ? 'warning' : ''}">${uncertain ? 'Perlu pemeriksaan ulang' : 'Hasil cukup yakin'}</span>
        </div>`;

    confidenceCard.hidden = false;
    confidenceText.textContent = percent.toFixed(2) + '%';
    confidenceBar.style.width = percent + '%';

    history.unshift({ nominal: data.nominal, confidence: percent, time: new Date().toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit' }) });
    history = history.slice(0, 5);
    localStorage.setItem('rupiahHistory', JSON.stringify(history));
    renderHistory();
}

function renderHistory() {
    if (!history.length) {
        historyList.innerHTML = '<p class="history-empty">Belum ada pemindaian.</p>';
        return;
    }

    historyList.innerHTML = history.map(item => `
        <div class="history-item">
            <strong>${formatNominal(item.nominal)}</strong>
            <span>${item.confidence.toFixed(1)}% · ${item.time}</span>
        </div>`).join('');
}

scanButton.addEventListener('click', runPrediction);

imageUpload.addEventListener('change', event => {
    const file = event.target.files[0];
    if (!file) return;

    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
        showToast('Format gambar harus JPG, PNG, atau WebP');
        return;
    }

    setPreview(file, URL.createObjectURL(file));
});

for (const eventName of ['dragenter', 'dragover']) {
    dropZone.addEventListener(eventName, event => {
        event.preventDefault();
        dropZone.classList.add('dragging');
    });
}

for (const eventName of ['dragleave', 'drop']) {
    dropZone.addEventListener(eventName, event => {
        event.preventDefault();
        dropZone.classList.remove('dragging');
    });
}

dropZone.addEventListener('drop', event => {
    const file = event.dataTransfer.files[0];
    if (file) setPreview(file, URL.createObjectURL(file));
});

clearHistory.addEventListener('click', () => {
    history = [];
    localStorage.removeItem('rupiahHistory');
    renderHistory();
});

document.getElementById('historyButton').addEventListener('click', () => {
    document.getElementById('historyPanel').scrollIntoView({ behavior: 'smooth' });
});

renderHistory();
