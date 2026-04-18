/**
 * Pain Classification Dashboard — Main JavaScript
 * Handles WebSocket communication, UI updates, and chart rendering.
 */

// === State ===
const state = {
    socket: null,
    isStreaming: false,
    sessionStart: null,
    timerInterval: null,
    frameCount: 0,
    painHistory: [],
    maxPspi: 0,
    totalPspi: 0,
    painFrames: 0,
    lastFps: 0,
    alertActive: false,
    severeCount: 0,
    SEVERE_ALERT_THRESHOLD: 30, // frames of sustained severe pain
};

// === Pain Colors ===
const PAIN_COLORS = {
    0: '#22c55e',
    1: '#eab308',
    2: '#f97316',
    3: '#ef4444',
};

const PAIN_LABELS = {
    0: 'No Pain',
    1: 'Mild Pain',
    2: 'Moderate Pain',
    3: 'Severe Pain',
};

// === Chart Setup ===
let painChart = null;

function initChart() {
    const ctx = document.getElementById('pain-chart').getContext('2d');
    
    painChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'PSPI Score',
                data: [],
                borderColor: '#6366f1',
                backgroundColor: 'rgba(99, 102, 241, 0.1)',
                fill: true,
                tension: 0.4,
                borderWidth: 2,
                pointRadius: 0,
                pointHitRadius: 10,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 0 },
            interaction: {
                intersect: false,
                mode: 'index'
            },
            scales: {
                x: {
                    display: false,
                },
                y: {
                    min: 0,
                    max: 10,
                    grid: {
                        color: 'rgba(255, 255, 255, 0.05)',
                    },
                    ticks: {
                        color: '#64748b',
                        font: { size: 10, family: 'Inter' },
                        stepSize: 2,
                    },
                    border: { display: false },
                }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(17, 24, 39, 0.9)',
                    borderColor: 'rgba(255, 255, 255, 0.1)',
                    borderWidth: 1,
                    titleFont: { family: 'Inter', size: 11 },
                    bodyFont: { family: 'Inter', size: 11 },
                    padding: 8,
                    displayColors: false,
                    callbacks: {
                        label: (ctx) => `PSPI: ${ctx.parsed.y.toFixed(1)}`
                    }
                }
            }
        }
    });
}

// === Socket.IO Connection ===
function connectSocket() {
    state.socket = io();
    
    state.socket.on('connect', () => {
        console.log('Connected to server');
        updateBadge('badge-connection', 'Connected', true);
    });
    
    state.socket.on('disconnect', () => {
        console.log('Disconnected from server');
        updateBadge('badge-connection', 'Disconnected', false);
    });
    
    state.socket.on('status', (data) => {
        console.log('Status:', data);
    });
    
    state.socket.on('frame', (data) => {
        handleFrame(data);
    });
}

// === Frame Handler ===
function handleFrame(data) {
    state.frameCount++;
    
    // Update video feed
    if (data.frame) {
        const img = document.getElementById('video-feed');
        img.src = 'data:image/jpeg;base64,' + data.frame;
    }
    
    // Update pain info
    if (data.pain) {
        updatePainDisplay(data.pain);
    }
    
    // Update AU bars
    if (data.action_units) {
        updateAUBars(data.action_units);
    }
    
    // Update performance metrics
    if (data.inference_time_ms) {
        document.getElementById('latency-value').textContent = 
            Math.round(data.inference_time_ms) + 'ms';
    }
    
    // Update FPS (based on received frames)
    updateFPS();
    
    // Update stats
    updateStats(data);
    
    // Update chart
    if (data.pain) {
        updateChart(data.pain.pspi_score);
    }
    
    // Check for alerts
    if (data.pain) {
        checkAlerts(data.pain);
    }
    
    // Update frame counter
    document.getElementById('stat-frames').textContent = state.frameCount;
}

// === UI Updates ===
function updatePainDisplay(pain) {
    const level = pain.level;
    const color = pain.color || PAIN_COLORS[level];
    
    // Pain level text
    const levelText = document.getElementById('pain-level-text');
    levelText.textContent = pain.label;
    levelText.style.color = color;
    
    // PSPI score
    document.getElementById('pain-pspi').textContent = `PSPI: ${pain.pspi_score.toFixed(1)}`;
    
    // Confidence
    document.getElementById('pain-confidence').textContent = 
        Math.round(pain.confidence * 100) + '%';
    
    // Gauge
    const gauge = document.getElementById('pain-gauge');
    gauge.classList.add('active');
    const percentage = Math.min((pain.pspi_score / 10) * 100, 100);
    document.getElementById('gauge-fill').style.width = percentage + '%';
    document.getElementById('gauge-marker').style.left = percentage + '%';
    
    // Level indicators
    for (let i = 0; i < 4; i++) {
        const el = document.getElementById(`level-${i}`);
        el.classList.toggle('active', i === level);
    }
    
    // Card glow effect
    const card = document.getElementById('pain-card');
    card.className = 'card pain-card';
    if (level >= 3) card.classList.add('severe');
    else if (level >= 2) card.classList.add('moderate');
    else if (level >= 1) card.classList.add('mild');
}

function updateAUBars(aus) {
    const auKeys = ['AU4', 'AU6', 'AU7', 'AU9', 'AU10', 'AU43'];
    
    auKeys.forEach(key => {
        const id = key.toLowerCase().replace('au', 'au');
        const value = aus[key] || 0;
        const fill = document.getElementById(`${id}-fill`);
        const valueEl = document.getElementById(`${id}-value`);
        
        if (fill) {
            fill.style.width = Math.min((value / 5) * 100, 100) + '%';
            
            // Color based on intensity
            if (value > 3) {
                fill.style.background = 'linear-gradient(90deg, #f97316, #ef4444)';
            } else if (value > 1.5) {
                fill.style.background = 'linear-gradient(90deg, #eab308, #f97316)';
            } else {
                fill.style.background = 'linear-gradient(90deg, #06b6d4, #6366f1)';
            }
        }
        if (valueEl) {
            valueEl.textContent = value.toFixed(1);
        }
    });
}

function updateChart(pspiScore) {
    if (!painChart) return;
    
    const now = new Date().toLocaleTimeString();
    
    painChart.data.labels.push(now);
    painChart.data.datasets[0].data.push(pspiScore);
    
    // Keep last 60 points
    if (painChart.data.labels.length > 60) {
        painChart.data.labels.shift();
        painChart.data.datasets[0].data.shift();
    }
    
    // Dynamic color based on current value
    const color = pspiScore > 6 ? '#ef4444' : 
                  pspiScore > 3 ? '#f97316' : 
                  pspiScore > 0.5 ? '#eab308' : '#22c55e';
    painChart.data.datasets[0].borderColor = color;
    painChart.data.datasets[0].backgroundColor = color.replace(')', ', 0.1)').replace('rgb', 'rgba');
    
    painChart.update();
}

function updateStats(data) {
    if (data.pain) {
        const pspi = data.pain.pspi_score;
        state.totalPspi += pspi;
        if (pspi > state.maxPspi) state.maxPspi = pspi;
        if (pspi > 0.5) state.painFrames++;
        
        // Average PSPI
        const avgPspi = state.totalPspi / state.frameCount;
        document.getElementById('stat-avg-pain').textContent = avgPspi.toFixed(1);
        
        // Max PSPI
        document.getElementById('stat-max-pain').textContent = state.maxPspi.toFixed(1);
        
        // Pain time percentage
        const painPct = (state.painFrames / state.frameCount * 100).toFixed(0);
        document.getElementById('stat-pain-time').textContent = painPct + '%';
    }
}

let fpsFrames = 0;
let fpsLastTime = Date.now();

function updateFPS() {
    fpsFrames++;
    const now = Date.now();
    const elapsed = now - fpsLastTime;
    
    if (elapsed >= 1000) {
        const fps = Math.round(fpsFrames * 1000 / elapsed);
        document.getElementById('fps-value').textContent = fps;
        fpsFrames = 0;
        fpsLastTime = now;
    }
}

function checkAlerts(pain) {
    if (pain.level >= 3) {
        state.severeCount++;
        if (state.severeCount >= state.SEVERE_ALERT_THRESHOLD && !state.alertActive) {
            showAlert('Sustained severe pain detected for ' + 
                      Math.round(state.severeCount / 15) + ' seconds');
        }
    } else {
        state.severeCount = 0;
    }
}

function showAlert(message) {
    state.alertActive = true;
    const toast = document.getElementById('alert-toast');
    document.getElementById('alert-message').textContent = message;
    toast.style.display = 'flex';
    
    // Auto-dismiss after 10s
    setTimeout(() => dismissAlert(), 10000);
}

function dismissAlert() {
    state.alertActive = false;
    document.getElementById('alert-toast').style.display = 'none';
}

// === Badge Updates ===
function updateBadge(id, text, active) {
    const badge = document.getElementById(id);
    badge.querySelector('.badge-text').textContent = text;
    badge.classList.toggle('connected', active);
    badge.classList.toggle('active', active);
}

// === Session Timer ===
function startTimer() {
    state.sessionStart = Date.now();
    state.timerInterval = setInterval(() => {
        const elapsed = Date.now() - state.sessionStart;
        const h = Math.floor(elapsed / 3600000).toString().padStart(2, '0');
        const m = Math.floor((elapsed % 3600000) / 60000).toString().padStart(2, '0');
        const s = Math.floor((elapsed % 60000) / 1000).toString().padStart(2, '0');
        document.getElementById('session-timer').textContent = `${h}:${m}:${s}`;
    }, 1000);
}

function stopTimer() {
    if (state.timerInterval) {
        clearInterval(state.timerInterval);
        state.timerInterval = null;
    }
}

// === Event Handlers ===
function setupEventHandlers() {
    // Start button
    document.getElementById('btn-start').addEventListener('click', () => {
        if (!state.isStreaming) {
            state.socket.emit('start_stream');
            state.isStreaming = true;
            
            document.getElementById('btn-start').disabled = true;
            document.getElementById('btn-stop').disabled = false;
            document.getElementById('video-overlay').classList.add('hidden');
            
            updateBadge('badge-camera', 'Camera On', true);
            startTimer();
            resetStats();
        }
    });
    
    // Stop button
    document.getElementById('btn-stop').addEventListener('click', () => {
        if (state.isStreaming) {
            state.socket.emit('stop_stream');
            state.isStreaming = false;
            
            document.getElementById('btn-start').disabled = false;
            document.getElementById('btn-stop').disabled = true;
            document.getElementById('video-overlay').classList.remove('hidden');
            
            updateBadge('badge-camera', 'Camera Off', false);
            stopTimer();
        }
    });
    
    // Reset button
    document.getElementById('btn-reset').addEventListener('click', () => {
        fetch('/api/reset', { method: 'POST' })
            .then(() => {
                document.getElementById('calibration-overlay').style.display = 'flex';
                setTimeout(() => {
                    document.getElementById('calibration-overlay').style.display = 'none';
                }, 3000);
            });
    });
    
    // Clear history
    document.getElementById('btn-clear-history').addEventListener('click', () => {
        if (painChart) {
            painChart.data.labels = [];
            painChart.data.datasets[0].data = [];
            painChart.update();
        }
    });
    
    // Alert dismiss
    document.getElementById('alert-dismiss').addEventListener('click', dismissAlert);
}

function resetStats() {
    state.frameCount = 0;
    state.painHistory = [];
    state.maxPspi = 0;
    state.totalPspi = 0;
    state.painFrames = 0;
    state.severeCount = 0;
    
    document.getElementById('stat-avg-pain').textContent = '0.0';
    document.getElementById('stat-max-pain').textContent = '0.0';
    document.getElementById('stat-pain-time').textContent = '0%';
    document.getElementById('stat-frames').textContent = '0';
}

// === Initialize ===
document.addEventListener('DOMContentLoaded', () => {
    initChart();
    connectSocket();
    setupEventHandlers();
    
    console.log('Dashboard initialized');
});
