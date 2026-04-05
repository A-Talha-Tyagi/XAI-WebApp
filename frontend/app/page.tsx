'use client';
import React, { useState, useCallback } from 'react';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

const CLASS_COLORS: Record<string, string> = {
  AbdomenCT:  '#6366f1',
  BreastMRI:  '#ec4899',
  ChestCT:    '#3b82f6',
  ChestXray:  '#10b981',
  Hand:       '#f59e0b',
  HeadCT:     '#ef4444',
};

interface PredictionResult {
  prediction: string;
  confidence: number;
  probabilities: Record<string, number>;
  heatmap: string;
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showHeatmap, setShowHeatmap] = useState(false);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    const dropped = e.dataTransfer.files[0];
    if (dropped) handleFile(dropped);
  }, []);

  const handleFile = (f: File) => {
    setFile(f);
    setResult(null);
    setError(null);
    setPreview(URL.createObjectURL(f));
  };

  const handlePredict = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) throw new Error('Prediction failed');
      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError('Could not connect to backend. Make sure it is running.');
    } finally {
      setLoading(false);
    }
  };

  const sortedProbs = result
    ? Object.entries(result.probabilities).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <main className="min-h-screen bg-gray-950 text-white p-6 font-mono">
      <div className="max-w-4xl mx-auto">
        <h1 className="text-3xl font-bold mb-1 text-white tracking-tight">
          Medical Image XAI
        </h1>
        <p className="text-gray-400 text-sm mb-8">
          ResNet-18 · Grad-CAM explainability · Medical MNIST
        </p>

        {/* Upload zone */}
        <div
          onDrop={handleDrop}
          onDragOver={(e) => e.preventDefault()}
          onClick={() => document.getElementById('file-input')?.click()}
          className="border-2 border-dashed border-gray-700 rounded-xl p-10 text-center cursor-pointer
                     hover:border-indigo-500 hover:bg-gray-900 transition-all mb-6"
        >
          <input
            id="file-input"
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
          />
          {preview ? (
            <img src={preview} alt="Preview" className="max-h-48 mx-auto rounded-lg" />
          ) : (
            <div className="text-gray-500">
              <p className="text-lg mb-1">Drop image here</p>
              <p className="text-xs">or click to browse</p>
            </div>
          )}
        </div>

        {file && (
          <button
            onClick={handlePredict}
            disabled={loading}
            className="w-full py-3 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50
                       rounded-lg font-semibold transition-colors mb-6"
          >
            {loading ? 'Analysing...' : 'Run Classification + Grad-CAM'}
          </button>
        )}

        {error && (
          <div className="bg-red-900/30 border border-red-700 rounded-lg p-4 mb-6 text-red-300 text-sm">
            {error}
          </div>
        )}

        {result && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Left: images */}
            <div className="space-y-4">
              <div className="bg-gray-900 rounded-xl p-4">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs text-gray-400 uppercase tracking-widest">
                    {showHeatmap ? 'Grad-CAM overlay' : 'Original'}
                  </span>
                  <button
                    onClick={() => setShowHeatmap(!showHeatmap)}
                    className="text-xs px-3 py-1 rounded-full border border-gray-700
                               hover:border-indigo-500 transition-colors"
                  >
                    Toggle Heatmap
                  </button>
                </div>
                <img
                  src={showHeatmap ? `data:image/png;base64,${result.heatmap}` : preview!}
                  alt={showHeatmap ? 'Grad-CAM heatmap' : 'Original'}
                  className="w-full rounded-lg"
                />
              </div>
              <div className="bg-gray-900 rounded-xl p-4 text-xs text-gray-400">
                <p className="font-semibold text-gray-300 mb-1">What is Grad-CAM?</p>
                <p>
                  Gradient-weighted Class Activation Mapping highlights which
                  pixels drove the model's prediction. Red regions had the
                  highest influence on the decision.
                </p>
              </div>
            </div>

            {/* Right: results */}
            <div className="space-y-4">
              <div className="bg-gray-900 rounded-xl p-5">
                <p className="text-xs text-gray-400 uppercase tracking-widest mb-1">Prediction</p>
                <p className="text-2xl font-bold" style={{ color: CLASS_COLORS[result.prediction] }}>
                  {result.prediction}
                </p>
                <p className="text-gray-400 text-sm mt-1">{result.confidence}% confidence</p>
              </div>

              <div className="bg-gray-900 rounded-xl p-5">
                <p className="text-xs text-gray-400 uppercase tracking-widest mb-4">
                  All Classes
                </p>
                <div className="space-y-3">
                  {sortedProbs.map(([cls, prob]) => (
                    <div key={cls}>
                      <div className="flex justify-between text-sm mb-1">
                        <span className={cls === result.prediction ? 'font-semibold' : 'text-gray-400'}>
                          {cls}
                        </span>
                        <span className="text-gray-400">{prob.toFixed(1)}%</span>
                      </div>
                      <div className="h-1.5 bg-gray-800 rounded-full overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all"
                          style={{
                            width: `${prob}%`,
                            backgroundColor: CLASS_COLORS[cls],
                            opacity: cls === result.prediction ? 1 : 0.4,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </main>
  );
}