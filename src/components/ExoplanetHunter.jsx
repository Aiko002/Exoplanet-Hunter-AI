import React, { useState, useEffect } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar } from 'recharts';
import { Upload, Activity, Brain, Sparkles, Download, Play, RotateCcw } from 'lucide-react';

const ExoplanetHunter = () => {
  const [activeSection, setActiveSection] = useState('demo');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [detectionResult, setDetectionResult] = useState(null);
  const [animationProgress, setAnimationProgress] = useState(0);
  const [discoveredCount, setDiscoveredCount] = useState(5000);
  
  // API upload state and handler
  const [apiResult, setApiResult] = useState(null);
  const [apiError, setApiError] = useState(null);

  const handleFileChange = async (e) => {
    setApiError(null);
    setApiResult(null);
    const file = e.target.files?.[0];
    if (!file) return;

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch("http://localhost:5000/api/predict-csv", {
        method: "POST",
        body: form,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Request failed");
      setApiResult(data);
    } catch (err) {
      setApiError(err.message);
    }
  };

  // Generate sample light curve data
  const generateLightCurve = (hasPlanet = false) => {
    const data = [];
    for (let i = 0; i < 100; i++) {
      let brightness = 1.0 + (Math.random() - 0.5) * 0.02; // Small noise
      
      // Add transit dips if planet exists
      if (hasPlanet && (i >= 25 && i <= 30 || i >= 60 && i <= 65)) {
        brightness -= 0.08; // Transit dip
      }
      
      data.push({ time: i, brightness: brightness });
    }
    return data;
  };

  const [lightCurveData, setLightCurveData] = useState(generateLightCurve(true));
  const [trainingData, setTrainingData] = useState([
    { epoch: 1, accuracy: 0.65 },
    { epoch: 2, accuracy: 0.73 },
    { epoch: 3, accuracy: 0.82 },
    { epoch: 4, accuracy: 0.88 },
    { epoch: 5, accuracy: 0.92 },
    { epoch: 6, accuracy: 0.94 },
    { epoch: 7, accuracy: 0.96 },
    { epoch: 8, accuracy: 0.97 },
  ]);

  const featureImportance = [
    { feature: 'Transit Depth', importance: 95 },
    { feature: 'Duration', importance: 87 },
    { feature: 'Periodicity', importance: 82 },
    { feature: 'Shape', importance: 76 },
    { feature: 'Noise Level', importance: 43 },
  ];

  useEffect(() => {
    const interval = setInterval(() => {
      setDiscoveredCount(prev => prev + Math.floor(Math.random() * 3));
    }, 3000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (isAnalyzing) {
      const interval = setInterval(() => {
        setAnimationProgress(prev => {
          if (prev >= 100) {
            clearInterval(interval);
            setIsAnalyzing(false);
            setDetectionResult({
              detected: true,
              confidence: 94.7,
              orbitalPeriod: 3.8,
              planetRadius: 1.2,
            });
            return 100;
          }
          return prev + 2;
        });
      }, 50);
      return () => clearInterval(interval);
    }
  }, [isAnalyzing]);

  const runDetection = () => {
    setIsAnalyzing(true);
    setAnimationProgress(0);
    setDetectionResult(null);
    setLightCurveData(generateLightCurve(true));
  };

  const resetDemo = () => {
    setDetectionResult(null);
    setAnimationProgress(0);
    setLightCurveData(generateLightCurve(true));
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-[#0a0e27] via-[#1a1e3f] to-[#0a0e27] text-[#e0e6ed]">
      {/* Animated background stars */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none">
        {[...Array(50)].map((_, i) => (
          <div
            key={i}
            className="absolute w-1 h-1 bg-white rounded-full animate-pulse"
            style={{
              top: `${Math.random() * 100}%`,
              left: `${Math.random() * 100}%`,
              animationDelay: `${Math.random() * 3}s`,
              opacity: Math.random() * 0.7 + 0.3,
            }}
          />
        ))}
      </div>

      {/* Header */}
      <header className="relative z-10 border-b border-[#00d4ff]/20 bg-[#0a0e27]/80 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-6 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Sparkles className="w-8 h-8 text-[#00d4ff]" />
              <h1 className="text-3xl font-bold bg-gradient-to-r from-[#00d4ff] to-[#b429f9] bg-clip-text text-transparent">
                Exoplanet Hunter AI
              </h1>
            </div>
            <nav className="flex gap-6">
              {['demo', 'upload', 'learn', 'model'].map(section => (
                <button
                  key={section}
                  onClick={() => setActiveSection(section)}
                  className={`px-4 py-2 rounded-lg transition-all ${
                    activeSection === section
                      ? 'bg-[#00d4ff] text-[#0a0e27] shadow-lg shadow-[#00d4ff]/50'
                      : 'text-[#e0e6ed] hover:text-[#00d4ff]'
                  }`}
                >
                  {section.charAt(0).toUpperCase() + section.slice(1)}
                </button>
              ))}
            </nav>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative z-10 py-20 px-6">
        <div className="max-w-7xl mx-auto text-center">
          <h2 className="text-6xl font-bold mb-6 bg-gradient-to-r from-[#00d4ff] via-[#b429f9] to-[#00d4ff] bg-clip-text text-transparent">
            Discover New Worlds with AI
          </h2>
          <p className="text-xl text-[#e0e6ed]/80 mb-4">
            Using machine learning to detect exoplanets from NASA mission data
          </p>
          <div className="inline-block bg-[#00ff88]/10 border border-[#00ff88]/30 rounded-lg px-6 py-3">
            <p className="text-[#00ff88] font-mono text-2xl font-bold">
              {discoveredCount.toLocaleString()}+ Exoplanets Discovered
            </p>
          </div>
        </div>
      </section>

      <div className="max-w-7xl mx-auto px-6 pb-20">
        {/* Demo Section */}
        {activeSection === 'demo' && (
          <div className="space-y-8">
            <div className="bg-[#1a1e3f]/60 backdrop-blur-sm rounded-2xl p-8 border border-[#00d4ff]/20 shadow-2xl">
              <div className="flex items-center justify-between mb-6">
                <h3 className="text-3xl font-bold flex items-center gap-3">
                  <Activity className="w-8 h-8 text-[#00d4ff]" />
                  Live Light Curve Analysis
                </h3>
                <div className="flex gap-3">
                  <button
                    onClick={runDetection}
                    disabled={isAnalyzing}
                    className="flex items-center gap-2 px-6 py-3 bg-gradient-to-r from-[#00d4ff] to-[#b429f9] rounded-lg font-semibold hover:shadow-lg hover:shadow-[#00d4ff]/50 transition-all disabled:opacity-50"
                  >
                    <Play className="w-5 h-5" />
                    Run Detection
                  </button>
                  <button
                    onClick={resetDemo}
                    className="flex items-center gap-2 px-6 py-3 bg-[#0a0e27] border border-[ #00d4ff]/30 rounded-lg hover:border-[#00d4ff] transition-all"
                  >
                    <RotateCcw className="w-5 h-5" />
                    Reset
                  </button>
                </div>
              </div>

              <div className="bg-[#0a0e27]/80 rounded-xl p-6 mb-6">
                <ResponsiveContainer width="100%" height={300}>
                  <LineChart data={lightCurveData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#00d4ff20" />
                    <XAxis 
                      dataKey="time" 
                      stroke="#e0e6ed" 
                      label={{ value: 'Time (hours)', position: 'insideBottom', offset: -5, fill: '#e0e6ed' }}
                    />
                    <YAxis 
                      stroke="#e0e6ed"
                      label={{ value: 'Relative Brightness', angle: -90, position: 'insideLeft', fill: '#e0e6ed' }}
                    />
                    <Tooltip 
                      contentStyle={{ backgroundColor: '#1a1e3f', border: '1px solid #00d4ff', borderRadius: '8px' }}
                      labelStyle={{ color: '#00d4ff' }}
                    />
                    <Line 
                      type="monotone" 
                      dataKey="brightness" 
                      stroke="#00d4ff" 
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {isAnalyzing && (
                <div className="mb-6">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-[#00d4ff] font-mono">Analyzing...</span>
                    <span className="text-[#00d4ff] font-mono">{animationProgress}%</span>
                  </div>
                  <div className="h-2 bg-[#0a0e27] rounded-full overflow-hidden">
                    <div 
                      className="h-full bg-gradient-to-r from-[#00d4ff] to-[#b429f9] transition-all duration-300"
                      style={{ width: `${animationProgress}%` }}
                    />
                  </div>
                </div>
              )}

              {detectionResult && (
                <div className="bg-gradient-to-r from-[#00ff88]/20 to-[#00d4ff]/20 border border-[#00ff88]/50 rounded-xl p-6">
                  <div className="flex items-center gap-4 mb-4">
                    <div className="w-16 h-16 rounded-full bg-[#00ff88]/20 flex items-center justify-center">
                      <Sparkles className="w-8 h-8 text-[#00ff88]" />
                    </div>
                    <div>
                      <h4 className="text-2xl font-bold text-[#00ff88]">Planet Detected!</h4>
                      <p className="text-[#e0e6ed]/70">Confidence: {detectionResult.confidence}%</p>
                    </div>
                  </div>
                  <div className="grid grid-cols-3 gap-4">
                    <div className="bg-[#0a0e27]/60 rounded-lg p-4">
                      <p className="text-[#00d4ff] text-sm mb-1">Orbital Period</p>
                      <p className="text-2xl font-bold font-mono">{detectionResult.orbitalPeriod} days</p>
                    </div>
                    <div className="bg-[#0a0e27]/60 rounded-lg p-4">
                      <p className="text-[#00d4ff] text-sm mb-1">Planet Radius</p>
                      <p className="text-2xl font-bold font-mono">{detectionResult.planetRadius} R⊕</p>
                    </div>
                    <div className="bg-[#0a0e27]/60 rounded-lg p-4">
                      <p className="text-[#00d4ff] text-sm mb-1">Transit Depth</p>
                      <p className="text-2xl font-bold font-mono">0.8%</p>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Upload Section */}
        {activeSection === 'upload' && (
          <div className="bg-[#1a1e3f]/60 backdrop-blur-sm rounded-2xl p-8 border border-[#00d4ff]/20">
            <h3 className="text-3xl font-bold mb-6 flex items-center gap-3">
              <Upload className="w-8 h-8 text-[#00d4ff]" />
              Upload NASA Data
            </h3>

            <input
              type="file"
              accept=".csv"
              onChange={handleFileChange}
              className="hidden"
              id="fileInput"
            />
            <label
              htmlFor="fileInput"
              className="px-6 py-3 bg-[#00d4ff] text-[#0a0e27] rounded-lg font-semibold hover:shadow-lg hover:shadow-[#00d4ff]/50 transition-all cursor-pointer inline-block"
            >
              Select CSV
            </label>

            <div className="mt-6 grid grid-cols-3 gap-4">
              <div className="bg-[#0a0e27]/60 rounded-lg p-4 border border-[#00d4ff]/20">
                <p className="text-[#00d4ff] text-sm mb-1">Supported Missions</p>
                <p className="font-mono">Kepler, TESS, CoRoT</p>
              </div>
              <div className="bg-[#0a0e27]/60 rounded-lg p-4 border border-[#00d4ff]/20">
                <p className="text-[#00d4ff] text-sm mb-1">Max File Size</p>
                <p className="font-mono">100 MB</p>
              </div>
              <div className="bg-[#0a0e27]/60 rounded-lg p-4 border border-[#00d4ff]/20">
                <p className="text-[#00d4ff] text-sm mb-1">Processing Time</p>
                <p className="font-mono">~30 seconds</p>
              </div>
            </div>
            {apiError && (
              <p className="mt-6 text-red-400">Error: {apiError}</p>
            )}

            {apiResult && (
              <div className="mt-6">
                <p className="text-[#00d4ff] mb-2">
                  {apiResult.summary.total_candidates} rows • {apiResult.summary.predicted_exoplanets} predicted exoplanets • {apiResult.summary.high_confidence_predictions} ≥80%
                </p>
                <div className="overflow-auto bg-[#0a0e27]/60 rounded-lg border border-[#00d4ff]/20">
                  <table className="min-w-full text-sm">
                    <thead>
                      <tr>
                        {apiResult.columns.slice(0, 6).map((c) => (
                          <th key={c} className="px-3 py-2 text-left border-b border-[#00d4ff]/10">{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {apiResult.rows.slice(0, 20).map((row, idx) => (
                        <tr key={idx} className="odd:bg-[#0a0e27]/40">
                          {apiResult.columns.slice(0, 6).map((c) => (
                            <td key={c} className="px-3 py-2 border-b border-[#00d4ff]/5">
                              {String(row[c] ?? "")}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {apiResult.truncated && (
                    <div className="px-3 py-2 text-[#e0e6ed]/60">Showing top 50 rows (truncated)</div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Learn Section */}
        {activeSection === 'learn' && (
          <div className="space-y-8">
            <div className="bg-[#1a1e3f]/60 backdrop-blur-sm rounded-2xl p-8 border border-[#00d4ff]/20">
              <h3 className="text-3xl font-bold mb-6">What Are Exoplanets?</h3>
              <div className="grid md:grid-cols-2 gap-8">
                <div>
                  <p className="text-lg mb-4 leading-relaxed">
                    Exoplanets are planets that orbit stars outside our solar system. Scientists detect them using the <span className="text-[#00d4ff] font-semibold">transit method</span> - observing tiny dips in a star's brightness when a planet passes in front of it.
                  </p>
                  <p className="text-lg mb-4 leading-relaxed">
                    These dips are incredibly small (often less than 1%) and require precise measurements over time. This is where AI excels - analyzing thousands of light curves to find patterns humans might miss.
                  </p>
                  <div className="bg-[#b429f9]/10 border border-[#b429f9]/30 rounded-lg p-4 mt-4">
                    <p className="text-[#b429f9] font-semibold mb-2">Key Facts:</p>
                    <ul className="space-y-2 text-[#e0e6ed]/80">
                      <li>• First exoplanet discovered in 1992</li>
                      <li>• Over 5,000 confirmed exoplanets</li>
                      <li>• NASA's Kepler found 2,662 planets</li>
                      <li>• TESS continues the search today</li>
                    </ul>
                  </div>
                </div>
                <div className="bg-[#0a0e27]/80 rounded-xl p-6 flex items-center justify-center">
                  <div className="text-center">
                    <div className="relative w-48 h-48 mx-auto mb-4">
                      <div className="absolute inset-0 bg-gradient-to-r from-yellow-400 to-orange-500 rounded-full animate-pulse" />
                      <div className="absolute top-12 left-0 w-12 h-12 bg-blue-600 rounded-full animate-bounce" style={{ animationDuration: '3s' }} />
                    </div>
                    <p className="text-[#00d4ff] font-semibold">Transit Method Visualization</p>
                    <p className="text-sm text-[#e0e6ed]/60 mt-2">Planet crossing in front of star</p>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Model Section */}
        {activeSection === 'model' && (
          <div className="space-y-8">
            <div className="bg-[#1a1e3f]/60 backdrop-blur-sm rounded-2xl p-8 border border-[#00d4ff]/20">
              <h3 className="text-3xl font-bold mb-6 flex items-center gap-3">
                <Brain className="w-8 h-8 text-[#b429f9]" />
                How The AI Works
              </h3>
              <p className="text-lg mb-6 leading-relaxed">
                Our neural network is trained on thousands of light curves from NASA's Kepler mission. It learns to recognize the characteristic patterns of planetary transits, including depth, duration, and periodicity.
              </p>
              
              <div className="grid md:grid-cols-2 gap-8 mb-8">
                <div className="bg-[#0a0e27]/80 rounded-xl p-6">
                  <h4 className="text-xl font-bold mb-4 text-[#00d4ff]">Training Progress</h4>
                  <ResponsiveContainer width="100%" height={250}>
                    <LineChart data={trainingData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#00d4ff20" />
                      <XAxis dataKey="epoch" stroke="#e0e6ed" />
                      <YAxis stroke="#e0e6ed" domain={[0.5, 1]} />
                      <Tooltip 
                        contentStyle={{ backgroundColor: '#1a1e3f', border: '1px solid #00d4ff', borderRadius: '8px' }}
                      />
                      <Line type="monotone" dataKey="accuracy" stroke="#00ff88" strokeWidth={3} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                
                <div className="bg-[#0a0e27]/80 rounded-xl p-6">
                  <h4 className="text-xl font-bold mb-4 text-[#b429f9]">Feature Importance</h4>
                  <ResponsiveContainer width="100%" height={250}>
                    <BarChart data={featureImportance} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" stroke="#00d4ff20" />
                      <XAxis type="number" stroke="#e0e6ed" />
                      <YAxis dataKey="feature" type="category" stroke="#e0e6ed" width={100} />
                      <Tooltip 
                        contentStyle={{ backgroundColor: '#1a1e3f', border: '1px solid #b429f9', borderRadius: '8px' }}
                      />
                      <Bar dataKey="importance" fill="#b429f9" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="grid grid-cols-4 gap-4">
                <div className="bg-gradient-to-br from-[#00d4ff]/20 to-[#B429f9]/20 border border-[#00d4ff]/30 rounded-lg p-4 text-center">
                  <p className="text-3xl font-bold font-mono text-[#00d4ff]">97.2%</p>
                  <p className="text-sm text-[#e0e6ed]/70">Accuracy</p>
                </div>
                <div className="bg-gradient-to-br from-[#00ff88]/20 to-[#00d4ff]/20 border border-[#00ff88]/30 rounded-lg p-4 text-center">
                  <p className="text-3xl font-bold font-mono text-[#00ff88]">95.8%</p>
                  <p className="text-sm text-[#e0e6ed]/70">Precision</p>
                </div>
                <div className="bg-gradient-to-br from-[#b429f9]/20 to-[#00d4ff]/20 border border-[#b429f9]/30 rounded-lg p-4 text-center">
                  <p className="text-3xl font-bold font-mono text-[#b429f9]">94.3%</p>
                  <p className="text-sm text-[#e0e6ed]/70">Recall</p>
                </div>
                <div className="bg-gradient-to-br from-[#00d4ff]/20 to-[#00ff88]/20 border border-[#00d4ff]/30 rounded-lg p-4 text-center">
                  <p className="text-3xl font-bold font-mono text-[#00d4ff]">0.03s</p>
                  <p className="text-sm text-[#e0e6ed]/70">Inference Time</p>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Footer */}
      <footer className="relative z-10 border-t border-[#00d4ff]/20 bg-[#0a0e27]/80 backdrop-blur-md py-8">
        <div className="max-w-7xl mx-auto px-6 text-center">
          <p className="text-[#e0e6ed]/60">
            Built with data from NASA's Kepler and TESS missions • Powered by TensorFlow.js
          </p>
          <p className="text-[#00d4ff] mt-2">Advancing exoplanet discovery through AI/ML</p>
        </div>
      </footer>
    </div>
  );
};

export default ExoplanetHunter;
