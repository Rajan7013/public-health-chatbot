const { S3Client, PutObjectCommand, GetObjectCommand, DeleteObjectCommand } = require("@aws-sdk/client-s3");
const { getSignedUrl } = require("@aws-sdk/s3-request-presigner"); // For generating pre-signed URLs

// R2 Configuration from environment variables
const R2_BUCKET_NAME = process.env.R2_BUCKET_NAME;
const R2_ACCOUNT_ID = process.env.R2_ACCOUNT_ID;
const R2_ACCESS_KEY_ID = process.env.R2_ACCESS_KEY_ID;
const R2_SECRET_ACCESS_KEY = process.env.R2_SECRET_ACCESS_KEY;
const R2_ENDPOINT = process.env.R2_ENDPOINT;

if (!R2_BUCKET_NAME || !R2_ACCOUNT_ID || !R2_ACCESS_KEY_ID || !R2_SECRET_ACCESS_KEY || !R2_ENDPOINT) {
    console.error("Cloudflare R2 environment variables are not fully set. Please check your .env file.");
    process.exit(1); // Exit if critical R2 config is missing
}

// Initialize S3Client for R2
const r2 = new S3Client({
    region: "auto", // R2 doesn't have traditional regions, "auto" is often used.
    endpoint: R2_ENDPOINT,
    credentials: {
        accessKeyId: R2_ACCESS_KEY_ID,
        secretAccessKey: R2_SECRET_ACCESS_KEY,
    },
});

/**
 * Uploads a file buffer to R2.
 * @param {string} key - The desired key (filename) in the R2 bucket.
 * @param {Buffer} fileBuffer - The buffer of the file to upload.
 * @param {string} contentType - The MIME type of the file (e.g., 'application/pdf').
 * @returns {Promise<object>} - Result of the upload.
 */
async function uploadFileToR2(key, fileBuffer, contentType) {
    const command = new PutObjectCommand({
        Bucket: R2_BUCKET_NAME,
        Key: key,
        Body: fileBuffer,
        ContentType: contentType,
    });
    return r2.send(command);
}

/**
 * Retrieves a file from R2.
 * @param {string} key - The key (filename) of the file to retrieve.
 * @returns {Promise<ReadableStream|undefined>} - Readable stream of the file, or undefined if not found.
 */
async function getFileFromR2(key) {
    try {
        const command = new GetObjectCommand({
            Bucket: R2_BUCKET_NAME,
            Key: key,
        });
        const response = await r2.send(command);
        return response.Body; // Returns a ReadableStream
    } catch (error) {
        if (error.name === 'NoSuchKey') {
            console.warn(`File not found in R2: ${key}`);
            return undefined;
        }
        console.error(`Error getting file from R2 (${key}):`, error);
        throw error;
    }
}

/**
 * Deletes a file from R2.
 * @param {string} key - The key (filename) of the file to delete.
 * @returns {Promise<object>} - Result of the deletion.
 */
async function deleteFileFromR2(key) {
    const command = new DeleteObjectCommand({
        Bucket: R2_BUCKET_NAME,
        Key: key,
    });
    return r2.send(command);
}

/**
 * Generates a pre-signed URL to publicly access a file (if bucket policy allows).
 * Note: R2 usually uses a Custom Domain or public bucket policy for public access.
 * Pre-signed URLs are typically for temporary private access.
 * For direct public access, ensure your R2 bucket has a public access policy.
 * For most use cases, a simple public URL is 'https://[R2_ACCOUNT_ID].r2.cloudflarestorage.com/[BUCKET_NAME]/[KEY]'
 * or via a Cloudflare Custom Domain setup for the bucket.
 * This function is more for temporary download links.
 * @param {string} key - The key (filename) of the file.
 * @param {number} expiresIn - Expiration time in seconds (default 3600 = 1 hour).
 * @returns {Promise<string>} - The pre-signed URL.
 */
async function getSignedDownloadUrl(key, expiresIn = 3600) {
    const command = new GetObjectCommand({
        Bucket: R2_BUCKET_NAME,
        Key: key,
    });
    return getSignedUrl(r2, command, { expiresIn });
}


module.exports = {
    uploadFileToR2,
    getFileFromR2,
    deleteFileFromR2,
    getSignedDownloadUrl,
};