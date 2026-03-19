/**
 * CT Image Viewer using Cornerstone.js
 *
 * Supports PNG/JPEG uploads with windowing presets for brain CT viewing.
 * This is a simplified implementation using canvas-based windowing simulation.
 * For true DICOM support, integrate cornerstone-core and cornerstone-wado-image-loader.
 */

class CTViewer {
    /**
     * Initialize CT viewer.
     *
     * @param {string} elementId - ID of the container element
     */
    constructor(elementId) {
        this.element = document.getElementById(elementId);
        if (!this.element) {
            throw new Error(`Element with id ${elementId} not found`);
        }
        this.currentImage = null;

        // Standard CT windowing presets (width/level)
        this.windowPresets = {
            brain: { ww: 80, wl: 40 },       // Brain parenchyma
            subdural: { ww: 200, wl: 80 },   // Subdural collections
            bone: { ww: 2800, wl: 600 },     // Skull fractures
            stroke: { ww: 40, wl: 40 },      // Early ischemic changes
        };

        this.currentPreset = null;
    }

    /**
     * Load an image from URL.
     *
     * @param {string} imageUrl - URL of the image to load
     * @returns {Promise<void>}
     */
    async loadImage(imageUrl) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.crossOrigin = "anonymous";

            img.onload = () => {
                this.currentImage = img;
                this.render();
                resolve();
            };

            img.onerror = (err) => {
                console.error('Failed to load image:', err);
                reject(new Error('Failed to load image'));
            };

            img.src = imageUrl;
        });
    }

    /**
     * Render the current image with optional windowing preset.
     *
     * @param {string|null} preset - Windowing preset name (brain, subdural, bone, stroke)
     */
    render(preset = null) {
        if (!this.currentImage) {
            console.warn('No image loaded');
            return;
        }

        // Get or create canvas
        let canvas = this.element.querySelector('canvas');
        if (!canvas) {
            canvas = document.createElement('canvas');
            this.element.innerHTML = '';
            this.element.appendChild(canvas);
        }

        // Set canvas dimensions
        canvas.width = this.currentImage.width;
        canvas.height = this.currentImage.height;
        canvas.style.width = '100%';
        canvas.style.height = 'auto';
        canvas.style.maxHeight = '600px';
        canvas.style.objectFit = 'contain';

        const ctx = canvas.getContext('2d');
        if (!ctx) {
            console.error('Failed to get canvas context');
            return;
        }

        // Draw the image
        ctx.drawImage(this.currentImage, 0, 0);

        // Apply windowing if preset specified
        if (preset && this.windowPresets[preset]) {
            this.currentPreset = preset;
            this.applyWindowing(ctx, canvas, this.windowPresets[preset]);
        }
    }

    /**
     * Apply CT windowing to the canvas.
     *
     * Windowing simulates the radiological practice of adjusting contrast
     * to highlight specific tissue types or pathologies.
     *
     * @param {CanvasRenderingContext2D} ctx - Canvas context
     * @param {HTMLCanvasElement} canvas - Canvas element
     * @param {Object} window - Window parameters
     * @param {number} window.ww - Window width
     * @param {number} window.wl - Window level (center)
     */
    applyWindowing(ctx, canvas, { ww, wl }) {
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const data = imageData.data;

        // Calculate window bounds
        const lower = wl - ww / 2;
        const upper = wl + ww / 2;

        // Apply windowing to each pixel
        for (let i = 0; i < data.length; i += 4) {
            // Convert to grayscale (weighted average)
            const gray = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];

            // Apply window/level transformation
            let val;
            if (gray <= lower) {
                val = 0;
            } else if (gray >= upper) {
                val = 255;
            } else {
                // Linear interpolation within window
                val = ((gray - lower) / ww) * 255;
            }

            // Set RGB channels to windowed value
            data[i] = val;     // R
            data[i + 1] = val; // G
            data[i + 2] = val; // B
            // Alpha channel (i+3) unchanged
        }

        ctx.putImageData(imageData, 0, 0);
    }

    /**
     * Apply a windowing preset to the current image.
     *
     * @param {string} presetName - Name of the preset (brain, subdural, bone, stroke)
     */
    setPreset(presetName) {
        if (!this.windowPresets[presetName]) {
            console.warn(`Unknown preset: ${presetName}`);
            return;
        }
        this.render(presetName);
    }

    /**
     * Reset to original image (no windowing).
     */
    reset() {
        this.currentPreset = null;
        this.render();
    }

    /**
     * Clear the viewer.
     */
    clear() {
        this.currentImage = null;
        this.currentPreset = null;
        this.element.innerHTML = '<p class="text-gray-400" id="ct-placeholder">No CT images uploaded</p>';
    }
}

// Export for use in other scripts
if (typeof module !== 'undefined' && module.exports) {
    module.exports = CTViewer;
}
