// C:\Users\rajan\public-health-chatbot\backend\server.js

const express = require('express');
const cors = require('cors');
const { Pool } = require('pg');
const dotenv = require('dotenv');
const axios = require('axios'); // ADD THIS LINE: Import axios for HTTP requests

dotenv.config(); // Load environment variables from .env file

const app = express();
const port = process.env.PORT || 5000;

// Middleware
app.use(cors()); // Enable CORS for all origins (for development)
app.use(express.json()); // Enable parsing of JSON request bodies

// --- PostgreSQL (Supabase) Connection ---
const pool = new Pool({
    connectionString: process.env.DATABASE_URL,
    ssl: {
        rejectUnauthorized: false // Required for Supabase in some environments
    }
});

pool.connect()
    .then(() => console.log('✅ Connected to PostgreSQL database via Supabase!'))
    .catch(err => console.error('❌ Database connection error', err));

// --- API Endpoints ---

// Test endpoint
app.get('/', (req, res) => {
    res.send('Node.js backend is running!');
});

// Example endpoint to fetch data from your database (if needed later)
app.get('/api/data', async (req, res) => {
    try {
        const result = await pool.query('SELECT * FROM your_table_name'); // Replace with your table
        res.json(result.rows);
    } catch (err) {
        console.error('Error fetching data:', err);
        res.status(500).send('Server Error');
    }
});


// ADD THIS NEW ENDPOINT BLOCK BELOW THIS LINE -----------------------------------

// Endpoint to query the Python AI Engine
app.post('/api/query-ai', async (req, res) => {
    const { question, userId } = req.body; // Expect question and optional userId from frontend
    
    if (!question) {
        return res.status(400).json({ success: false, message: 'Question is required.' });
    }

    try {
        // Forward the question to the Python AI API server
        console.log(`➡️ Forwarding query to AI Engine: ${question}`);
        const aiResponse = await axios.post(`${process.env.AI_ENGINE_URL}/api/query`, {
            question: question,
            user_id: userId // Pass userId if available
        });

        // The Python AI API returns { answer: "...", source: "...", success: true/false }
        res.json(aiResponse.data);

    } catch (error) {
        console.error('❌ Error calling AI Engine:', error.message);
        if (error.response) {
            // The AI Engine responded with an error status (e.g., 400, 500)
            console.error('AI Engine error response data:', error.response.data);
            res.status(error.response.status).json({
                success: false,
                message: 'Error from AI Engine',
                details: error.response.data
            });
        } else if (error.request) {
            // The request was made but no response was received (e.g., AI Engine not running)
            console.error('No response from AI Engine. Is it running on port 8000?');
            res.status(503).json({
                success: false,
                message: 'AI Engine is unavailable. Please ensure it is running.',
                details: error.message
            });
        } else {
            // Something else happened while setting up the request
            res.status(500).json({
                success: false,
                message: 'Internal server error when contacting AI Engine',
                details: error.message
            });
        }
    }
});

// END OF NEW ENDPOINT BLOCK --------------------------------------------------


// Start the server
app.listen(port, () => {
    console.log(`🚀 Server is running on port ${port}`);
});