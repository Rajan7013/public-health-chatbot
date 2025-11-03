/*
 * s3Client.js
 *
 * This file configures and exports the AWS S3 client, specifically
 * pointed to the Cloudflare R2 S3-compatible endpoint.
 * All credentials (keys, endpoint) are loaded securely
 * from environment variables.
 */

require('dotenv').config(); // Ensure environment variables are loaded
const { S3 } = require('aws-sdk');

// 1. Retrieve R2 credentials from environment variables
const R2_ENDPOINT = process.env.R2_ENDPOINT;
const R2_ACCESS_KEY_ID = process.env.R2_ACCESS_KEY_ID;
const R2_SECRET_ACCESS_KEY = process.env.R2_SECRET_ACCESS_KEY;
const R2_BUCKET_NAME = process.env.R2_BUCKET_NAME;

// 2. Validate that all required environment variables are set
if (!R2_ENDPOINT || !R2_ACCESS_KEY_ID || !R2_SECRET_ACCESS_KEY || !R2_BUCKET_NAME) {
    console.error('Missing required R2 environment variables!');
    console.error('Please check your backend/.env file for:');
    console.error('R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET_NAME');
    process.exit(1); // Exit the process if configuration is missing
}

// 3. Configure and initialize the S3 client
const s3 = new S3({
    endpoint: R2_ENDPOINT,
    accessKeyId: R2_ACCESS_KEY_ID,
    secretAccessKey: R2_SECRET_ACCESS_KEY,
    signatureVersion: 'v4', // Required for R2
    region: 'auto', // R2 specific region setting
});

console.log('S3 Client configured for Cloudflare R2 endpoint.');

// 4. Export the configured client and bucket name for use in other files
module.exports = { s3, R2_BUCKET_NAME };