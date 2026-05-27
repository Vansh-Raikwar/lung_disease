/**
 * 🫁 Lungs Disease Diagnosis — Frontend Logic
 * Handles file upload, API communication, and result rendering.
 */

// ─── Constants ────────────────────────────────────────────
const CLASS_CONFIG = [
    { name: 'COVID-19',   key: 'covid',     emoji: '🦠', color: '#ef4444', description: 'COVID-19 detected — The X-ray shows patterns consistent with COVID-19 infection such as ground-glass opacities.' },
    { name: 'Normal',     key: 'normal',    emoji: '✅', color: '#10b981', description: 'Normal — The chest X-ray appears healthy with no significant abnormalities detected.' },
    { name: 'Pneumonia',  key: 'pneumonia', emoji: '🫁', color: '#f59e0b', description: 'Pneumonia detected — The X-ray shows patterns consistent with bacterial or viral pneumonia.' },
];

// ─── DOM Elements ─────────────────────────────────────────
const uploadArea     = document.getElementById('uploadArea');
const uploadBtn      = document.getElementById('uploadBtn');
const fileInput      = document.getElementById('fileInput');
const uploadSection  = document.getElementById('uploadSection');
const loadingSection = document.getElementById('loadingSection');
const resultsSection = document.getElementById('resultsSection');
const infoSection    = document.getElementById('infoSection');
const previewImage   = document.getElementById('previewImage');
const diagnosisCard  = document.getElementById('diagnosisCard');
const diagnosisEmoji = document.getElementById('diagnosisEmoji');
const diagnosisLabel = document.getElementById('diagnosisLabel');
const diagnosisConf  = document.getElementById('diagnosisConfidence');
const diagnosisDesc  = document.getElementById('diagnosisDescription');
const probBars       = document.getElementById('probBars');
const analyzeAnother = document.getElementById('analyzeAnother');

// ─── Background Particles ─────────────────────────────────
function createParticles() {
    const container = document.getElementById('bgParticles');
    for (let i = 0; i < 25; i++) {
        const particle = document.createElement('div');
        particle.className = 'particle';
        particle.style.left = Math.random() * 100 + '%';
        particle.style.animationDuration = (8 + Math.random() * 15) + 's';
        particle.style.animationDelay = Math.random() * 10 + 's';
        particle.style.width = (2 + Math.random() * 3) + 'px';
        particle.style.height = particle.style.width;
        particle.style.opacity = 0.1 + Math.random() * 0.3;
        container.appendChild(particle);
    }
}
createParticles();

// ─── File Upload Handlers ─────────────────────────────────
uploadBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
});

uploadArea.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

// Drag & Drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('drag-over');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});

// Analyze Another
analyzeAnother.addEventListener('click', () => {
    showUpload();
    fileInput.value = '';
});

// ─── State Management ─────────────────────────────────────
function showUpload() {
    uploadSection.style.display = '';
    loadingSection.style.display = 'none';
    resultsSection.style.display = 'none';
    infoSection.style.display = '';
}

function showLoading() {
    uploadSection.style.display = 'none';
    loadingSection.style.display = '';
    resultsSection.style.display = 'none';
    infoSection.style.display = 'none';
}

function showResults() {
    uploadSection.style.display = 'none';
    loadingSection.style.display = 'none';
    resultsSection.style.display = '';
    infoSection.style.display = 'none';
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function showError(message) {
    uploadSection.style.display = '';
    loadingSection.style.display = 'none';
    resultsSection.style.display = 'none';
    infoSection.style.display = '';

    // Insert error card above upload
    const existing = document.querySelector('.error-card');
    if (existing) existing.remove();

    const errorCard = document.createElement('div');
    errorCard.className = 'error-card';
    errorCard.innerHTML = `<h3>❌ Analysis Failed</h3><p>${message}</p>`;
    uploadSection.insertBefore(errorCard, uploadSection.firstChild);

    setTimeout(() => errorCard.remove(), 8000);
}

// ─── File Processing ──────────────────────────────────────
async function handleFile(file) {
    // Validate file type
    if (!['image/png', 'image/jpeg', 'image/jpg'].includes(file.type)) {
        showError('Please upload a valid image file (PNG or JPG).');
        return;
    }

    // Validate file size (10MB max)
    if (file.size > 10 * 1024 * 1024) {
        showError('File size exceeds 10MB limit.');
        return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
    };
    reader.readAsDataURL(file);

    // Show loading
    showLoading();

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.error || `Server returned ${response.status}`);
        }

        const data = await response.json();
        renderResults(data);
    } catch (error) {
        console.error('Prediction failed:', error);
        showError(error.message || 'Failed to analyze image. Please try again.');
    }
}

// ─── Render Results ───────────────────────────────────────
function renderResults(data) {
    const { predicted_class, confidence, probabilities } = data;
    const classInfo = CLASS_CONFIG[predicted_class];

    // Set diagnosis card
    diagnosisCard.className = `result-diagnosis-card ${classInfo.key}`;
    diagnosisEmoji.textContent = classInfo.emoji;
    diagnosisLabel.textContent = classInfo.name;
    diagnosisConf.textContent = (confidence * 100).toFixed(1) + '%';
    diagnosisDesc.textContent = classInfo.description;

    // Build probability bars
    probBars.innerHTML = '';
    probabilities.forEach((prob, i) => {
        const cls = CLASS_CONFIG[i];
        const pct = (prob * 100).toFixed(1);
        const isTop = i === predicted_class;

        const item = document.createElement('div');
        item.className = 'prob-bar-item';
        item.innerHTML = `
            <div class="prob-bar-header">
                <span class="prob-bar-name">${cls.emoji} ${isTop ? '★ ' : ''}${cls.name}</span>
                <span class="prob-bar-value" style="color: ${cls.color}">${pct}%</span>
            </div>
            <div class="prob-bar-track">
                <div class="prob-bar-fill ${cls.key}" id="bar-${cls.key}"></div>
            </div>
        `;
        probBars.appendChild(item);
    });

    showResults();

    // Animate bars after DOM is ready
    requestAnimationFrame(() => {
        setTimeout(() => {
            probabilities.forEach((prob, i) => {
                const bar = document.getElementById(`bar-${CLASS_CONFIG[i].key}`);
                if (bar) bar.style.width = (prob * 100) + '%';
            });
        }, 100);
    });
}
