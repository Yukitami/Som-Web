// server.js
const express = require('express');
const multer = require('multer');
const { execFile } = require('child_process');
const fs = require('fs');
const path = require('path');
const cors = require('cors');

const app = express();
const port = 3000;

app.use(cors());
app.use(express.json());

app.use(express.static(path.join(__dirname, 'public')));

app.get('/', (req, res) => {
    res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

const storage = multer.diskStorage({
    destination: (req, file, cb) => cb(null, 'uploads/'),
    filename: (req, file, cb) => {
        const uniqueSuffix = Date.now() + '-' + Math.round(Math.random() * 1E9);
        cb(null, file.fieldname + '-' + uniqueSuffix + path.extname(file.originalname));
    }
});
const upload = multer({ storage: storage });

// Endpoint to train a model.
app.post('/train', upload.single('csvFile'), (req, res) => {
    if (!req.file) return res.status(400).send('No file uploaded.');

    const { gridSize, iterations, learningRate, initialRadius, distanceMetric } = req.body;
    const isToroidal = !!req.body.isToroidal ? '1' : '0';
    const calculateLabels = !!req.body.calculateLabels ? '1' : '0';
    const modelId = path.parse(req.file.filename).name;

    const args = [
        req.file.path,
        gridSize, iterations, learningRate, initialRadius,
        distanceMetric,
        isToroidal,
        calculateLabels
    ];

    execFile('./som_trainer', args, { maxBuffer: 1024 * 1024 * 50 }, (error, stdout, stderr) => {
        fs.unlink(req.file.path, () => {}); // Clean up uploaded CSV
        
        if (error) {
            console.error(`Trainer Stderr: ${stderr}`);
            return res.status(500).send(`Trainer Error: ${stderr}`);
        }

        try {
            const results = JSON.parse(stdout);
            
            const modelPath = path.join('uploads', `${modelId}.json`);
            fs.writeFile(modelPath, stdout, (err) => {
                if (err) {
                    console.error("Error saving model file:", err);
                }
            });

            res.json({ data: results, modelId: modelId });
        } catch (e) {
            console.error("JSON Parsing Error:", e);
            console.error("Raw stdout from C:", stdout);
            res.status(500).send('Failed to parse JSON from trainer C program.');
        }
    });
});

// Upload pre-trained model (CSV or JSON)
app.post('/upload-model', upload.single('modelFile'), (req, res) => {
    if (!req.file) return res.status(400).send('No file uploaded.');

    const ext = path.extname(req.file.originalname).toLowerCase();
    const tempPath = req.file.path;
    const modelId = path.parse(req.file.filename).name;
    const modelPath = path.join('uploads', `${modelId}.json`);

    let model;

    try {
        if (ext === '.json') {
            model = JSON.parse(fs.readFileSync(tempPath, 'utf8'));
        } else if (ext === '.csv') {
            const lines = fs.readFileSync(tempPath, 'utf8').trim().split('\n');
            let lineIdx = 0;
            model = {};
            model.grid_size = parseInt(lines[lineIdx++].split(':')[1]);
            model.num_features = parseInt(lines[lineIdx++].split(':')[1]);
            model.distance_metric = parseInt(lines[lineIdx++].split(':')[1]);
            model.min_values = lines[lineIdx++].split(',').map(Number);
            model.max_values = lines[lineIdx++].split(',').map(Number);
            model.unique_labels = lines[lineIdx++].split(',').map(l => l.trim().replace(/^"|"$/g, ''));
            model.label_grid = [];
            for (let i = 0; i < model.grid_size; i++) {
                model.label_grid.push(lines[lineIdx++].split(',').map(Number));
            }
            model.u_matrix = [];
            for (let i = 0; i < model.grid_size; i++) {
                model.u_matrix.push(lines[lineIdx++].split(',').map(Number));
            }
            model.grid = [];
            for (let i = 0; i < model.grid_size; i++) {
                const rowWeights = lines[lineIdx++].split(',').map(Number);
                const row = [];
                for (let k = 0; k < rowWeights.length; k += model.num_features) {
                    row.push(rowWeights.slice(k, k + model.num_features));
                }
                model.grid.push(row);
            }
        } else {
            throw new Error('Unsupported file type. Use .csv or .json');
        }

        fs.writeFileSync(modelPath, JSON.stringify(model));
        res.json({ modelId });
    } catch (e) {
        res.status(500).send('Failed to process uploaded model: ' + e.message);
    } finally {
        fs.unlink(tempPath, () => {});
    }
});

// Download model as JSON
app.get('/download/json/:modelId', (req, res) => {
    const modelId = req.params.modelId;
    const modelPath = path.join('uploads', `${modelId}.json`);
    if (!fs.existsSync(modelPath)) return res.status(404).send('Model not found.');

    res.download(modelPath, `${modelId}.json`);
});

// Download model as CSV
app.get('/download/csv/:modelId', (req, res) => {
    const modelId = req.params.modelId;
    const modelPath = path.join('uploads', `${modelId}.json`);
    if (!fs.existsSync(modelPath)) return res.status(404).send('Model not found.');

    const model = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
    let csvContent = '';
    csvContent += `grid_size:${model.grid_size}\n`;
    csvContent += `num_features:${model.num_features}\n`;
    csvContent += `distance_metric:${model.distance_metric}\n`;
    csvContent += model.min_values.join(',') + '\n';
    csvContent += model.max_values.join(',') + '\n';
    csvContent += model.unique_labels.map(l => `"${l}"`).join(',') + '\n';
    model.label_grid.forEach(row => {
        csvContent += row.join(',') + '\n';
    });
    model.u_matrix.forEach(row => {
        csvContent += row.join(',') + '\n';
    });
    model.grid.forEach(row => {
        csvContent += row.flat().join(',') + '\n';
    });

    res.header('Content-Type', 'text/csv');
    res.attachment(`${modelId}.csv`);
    res.send(csvContent);
});

// Compare two models
app.post('/compare', (req, res) => {
    const { modelId1, modelId2 } = req.body;
    const path1 = path.join('uploads', `${modelId1}.json`);
    const path2 = path.join('uploads', `${modelId2}.json`);
    if (!fs.existsSync(path1) || !fs.existsSync(path2)) return res.status(404).send('Model not found.');

    const model1 = JSON.parse(fs.readFileSync(path1, 'utf8'));
    const model2 = JSON.parse(fs.readFileSync(path2, 'utf8'));

    if (model1.grid_size !== model2.grid_size || model1.num_features !== model2.num_features) {
        return res.status(400).send('Models not comparable (different sizes or features).');
    }

    let sumSq = 0;
    let count = 0;
    for (let i = 0; i < model1.grid_size; i++) {
        for (let j = 0; j < model1.grid_size; j++) {
            for (let f = 0; f < model1.num_features; f++) {
                const diff = model1.grid[i][j][f] - model2.grid[i][j][f];
                sumSq += diff * diff;
                count++;
            }
        }
    }
    const mse = sumSq / count;

    res.json({ mse });
});

// Predict vector endpoint (using model JSON in JS for simplicity, since C parser is complex)
app.post('/predict-vector', (req, res) => {
    const { modelId, vectors } = req.body;
    if (!modelId || !vectors) return res.status(400).send('Missing modelId or vectors.');

    const modelPath = path.join('uploads', `${modelId}.json`);
    if (!fs.existsSync(modelPath)) return res.status(404).send('Model not found.');

    const model = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
    const grid = model.grid;
    const gridSize = model.grid_size;
    const numFeatures = model.num_features;
    const labelGrid = model.label_grid;
    const uniqueLabels = model.unique_labels;
    const minValues = model.min_values;
    const maxValues = model.max_values;
    const distanceMetric = model.distance_metric || 0; // 0: euclidean

    function featureDistance(a, b, metric) {
        let sum = 0;
        if (metric === 0) {
            for (let i = 0; i < numFeatures; i++) sum += (a[i] - b[i]) ** 2;
            return Math.sqrt(sum);
        } else {
            for (let i = 0; i < numFeatures; i++) sum += Math.abs(a[i] - b[i]);
            return sum;
        }
    }

    const vectorLines = vectors.split('\n').filter(line => line.trim());
    const predictions = vectorLines.map(line => {
        let vector = line.split(',').map(Number);
        if (vector.length !== numFeatures) return { error: 'Invalid vector length' };
        
        // Normalize the input vector using the model's min/max
        for (let f = 0; f < numFeatures; f++) {
            const range = maxValues[f] - minValues[f];
            vector[f] = (range > 1e-9) ? (vector[f] - minValues[f]) / range : 0.0;
        }

        // Collect all distances
        const neurons = [];
        for (let i = 0; i < gridSize; i++) {
            for (let j = 0; j < gridSize; j++) {
                const d = featureDistance(vector, grid[i][j], distanceMetric);
                const labelId = labelGrid ? labelGrid[i][j] : -1;
                const label = labelId >= 0 ? uniqueLabels[labelId] : 'none';
                neurons.push({ x: i, y: j, distance: d, label });
            }
        }

        // Sort by distance
        neurons.sort((a, b) => a.distance - b.distance);

        // Get BMU (closest)
        const bmu = neurons[0];

        // Get top 5 closest neighbors (including BMU)
        const closestNeighbors = neurons.slice(0, 5);

        return { bmu_x: bmu.x, bmu_y: bmu.y, label: bmu.label, closest_neighbors: closestNeighbors };
    });

    res.json({ predictions });
});

// Predict label endpoint (find average weights for label)
app.post('/predict-label', (req, res) => {
    const { modelId, label } = req.body;
    if (!modelId || !label) return res.status(400).send('Missing modelId or label.');

    const modelPath = path.join('uploads', `${modelId}.json`);
    if (!fs.existsSync(modelPath)) return res.status(404).send('Model not found.');

    const model = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
    const grid = model.grid;
    const gridSize = model.grid_size;
    const numFeatures = model.num_features;
    const labelGrid = model.label_grid;
    const uniqueLabels = model.unique_labels;
    const minValues = model.min_values;
    const maxValues = model.max_values;

    const labelId = uniqueLabels.indexOf(label);
    if (labelId === -1) return res.status(400).send('Label not found in model.');

    const positions = [];
    const averageWeights = new Array(numFeatures).fill(0);
    let count = 0;

    for (let i = 0; i < gridSize; i++) {
        for (let j = 0; j < gridSize; j++) {
            if (labelGrid[i][j] === labelId) {
                positions.push({ x: i, y: j });
                for (let f = 0; f < numFeatures; f++) {
                    averageWeights[f] += grid[i][j][f];
                }
                count++;
            }
        }
    }

    if (count === 0) return res.status(404).send('No neurons with this label.');

    averageWeights.forEach((val, idx) => { averageWeights[idx] = val / count; });

    // Denormalize average weights
    averageWeights.forEach((val, idx) => {
        const range = maxValues[idx] - minValues[idx];
        averageWeights[idx] = val * range + minValues[idx];
    });

    res.json({ average_weights: averageWeights, positions });
});

app.listen(port, () => {
    console.log(`SOM backend server listening at http://localhost:${port}`);
    if (!fs.existsSync('uploads')) fs.mkdirSync('uploads');
});


