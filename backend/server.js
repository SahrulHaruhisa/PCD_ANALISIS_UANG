const path = require('path');
const os = require('os');
const fs = require('fs');
const { spawn } = require('child_process');

const express = require('express');
const multer = require('multer');
const sharp = require('sharp');

const app = express();
const PORT = process.env.PORT || 3000;
const ROOT_DIR = path.resolve(__dirname, '..');

const USD_RATE_TTL_MS = 60 * 60 * 1000;
const USD_RATE_RETRY_MS = 5 * 60 * 1000;
const FALLBACK_IDR_PER_USD = 18400;
let usdRateCache = null;

async function getUsdRate() {
    const now = Date.now();

    if (usdRateCache) {
        const ttl = usdRateCache.source === 'live' ? USD_RATE_TTL_MS : USD_RATE_RETRY_MS;
        if (now - usdRateCache.fetchedAt < ttl) return usdRateCache;
    }

    try {
        const response = await fetch('https://open.er-api.com/v6/latest/USD', {
            signal: AbortSignal.timeout(5000)
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const data = await response.json();
        const rate = data?.rates?.IDR;
        if (typeof rate !== 'number' || !Number.isFinite(rate) || rate <= 0) {
            throw new Error('Kurs IDR tidak tersedia');
        }

        usdRateCache = { idrPerUsd: rate, source: 'live', fetchedAt: now };
    } catch (error) {
        if (usdRateCache) {
            usdRateCache = { ...usdRateCache, source: 'cached', fetchedAt: now };
        } else {
            console.error('Gagal mengambil kurs USD:', error.message);
            usdRateCache = { idrPerUsd: FALLBACK_IDR_PER_USD, source: 'fallback', fetchedAt: now };
        }
    }

    return usdRateCache;
}

const pythonCommand = process.platform === 'win32' ? 'python' : 'python3';
const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: 10 * 1024 * 1024 },
    fileFilter: (request, file, callback) => {
        if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.mimetype)) {
            callback(new Error('Format gambar harus JPG, PNG, atau WebP'));
            return;
        }
        callback(null, true);
    }
});

app.use(express.static(path.join(ROOT_DIR, 'public')));

const worker = spawn(pythonCommand, [path.join(__dirname, 'inference_worker.py')], {
    cwd: ROOT_DIR,
    env: { ...process.env, TF_CPP_MIN_LOG_LEVEL: '2' }
});

let workerReady = false;
let responseResolver = null;

worker.stdout.setEncoding('utf8');
worker.stdout.on('data', data => {
    for (const line of data.split(/\r?\n/).map(value => value.trim()).filter(Boolean)) {
        try {
            const payload = JSON.parse(line);
            if (payload.status === 'ready') {
                workerReady = true;
                console.log('Model inference worker ready');
            } else if (responseResolver) {
                const resolve = responseResolver;
                responseResolver = null;
                resolve(payload);
            }
        } catch (error) {
            console.error('Worker output tidak valid:', line);
        }
    }
});

worker.stderr.on('data', data => {
    const message = data.toString().trim();
    if (message) console.error(message);
});

worker.on('exit', code => {
    workerReady = false;
    console.error(`Inference worker berhenti dengan kode ${code}`);
});

app.post('/api/predict', (request, response) => {
    upload.single('image')(request, response, async uploadError => {
        if (uploadError) {
            response.status(400).json({ status: 'error', message: uploadError.message });
            return;
        }

        if (!request.file) {
            response.status(400).json({ status: 'error', message: 'Gambar belum dipilih' });
            return;
        }

        if (!workerReady) {
            response.status(503).json({ status: 'error', message: 'Model sedang dimuat. Coba lagi beberapa detik.' });
            return;
        }

        const tempPath = path.join(os.tmpdir(), `rupiah-${Date.now()}-${Math.round(Math.random() * 1e9)}.jpg`);

        try {
            await sharp(request.file.buffer)
                .rotate()
                .resize(224, 224, { fit: 'contain', background: '#ffffff' })
                .jpeg({ quality: 92 })
                .toFile(tempPath);

            const prediction = await new Promise((resolve, reject) => {
                const timeout = setTimeout(() => {
                    responseResolver = null;
                    reject(new Error('Inference timeout'));
                }, 60000);

                responseResolver = payload => {
                    clearTimeout(timeout);
                    resolve(payload);
                };

                worker.stdin.write(tempPath + '\n');
            });

            fs.unlink(tempPath, () => {});

            if (prediction.status !== 'success') {
                response.status(500).json(prediction);
                return;
            }

            response.json(prediction);
        } catch (error) {
            fs.unlink(tempPath, () => {});
            response.status(500).json({ status: 'error', message: error.message });
        }
    });
});

app.get('/api/health', (request, response) => {
    response.json({ status: workerReady ? 'ready' : 'loading', model: 'model_v2.keras' });
});

app.get('/api/rate', async (request, response) => {
    const rate = await getUsdRate();
    response.json({
        status: 'success',
        currency: 'USD',
        idrPerUsd: rate.idrPerUsd,
        source: rate.source,
        updatedAt: new Date(rate.fetchedAt).toISOString()
    });
});

app.listen(PORT, () => {
    console.log(`RupiahVision berjalan di http://localhost:${PORT}`);
});
