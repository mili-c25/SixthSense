
import { useState, useRef, useEffect } from 'react'
import './App.css'

function App() {
  const [data, setData] = useState({
    version: "1.0",
    timestamp: new Date().toISOString(),
    objects: [],
    movement_warning: "WAITING FOR CAMERA"
  })

  const [backendStatus, setBackendStatus] = useState('DISCONNECTED')
  const [detectionHistory, setDetectionHistory] = useState([])
  const [activeTab, setActiveTab] = useState('Overview')

  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const wsRef = useRef(null)
  const sendingRef = useRef(false)

  const [cameraActive, setCameraActive] = useState(false)
  const [cameraError, setCameraError] = useState('')

  // Start the user's camera
  const startCamera = async () => {
    try {
      setCameraError('')

      if (streamRef.current) {
        stopCamera()
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Camera access is not supported by this browser.')
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false
      })

      streamRef.current = stream
      setCameraActive(true)

    } catch (error) {
      console.error('Camera error:', error)

      streamRef.current?.getTracks().forEach(track => track.stop())
      streamRef.current = null

      setCameraActive(false)

      if (error.name === 'NotReadableError') {
        setCameraError('Camera is already being used by another application.')
      } else if (error.name === 'NotAllowedError') {
        setCameraError('Camera permission denied. Allow camera access.')
      } else {
        setCameraError(error.message || 'Unable to access camera.')
      }
    }
  }

  // Stop the camera and backend connection
  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }

    setCameraActive(false)
    setBackendStatus('DISCONNECTED')
    setCameraError('')
    sendingRef.current = false
  }

  // Attach the camera stream after the video element is rendered
  useEffect(() => {
    if (!cameraActive || !streamRef.current || !videoRef.current) {
      return
    }

    videoRef.current.srcObject = streamRef.current

    videoRef.current.play().catch(error => {
      console.error('Video playback error:', error)
      setCameraError('Unable to display the camera feed.')
    })
  }, [cameraActive])

  // Connect to the backend and send camera frames
  useEffect(() => {
    if (!cameraActive || !videoRef.current) {
      return
    }

    const video = videoRef.current
    const canvas = document.createElement('canvas')
    const context = canvas.getContext('2d')

    if (!context) {
      console.error('Unable to initialize camera frame processing.')
      return
    }

    let intervalId = null

    const socket = new WebSocket(
      'ws://127.0.0.1:8000/ws/detection'
    )

    wsRef.current = socket
    socket.onopen = () => {
      console.log('Connected to SixthSense backend.')
      setBackendStatus('CONNECTED')
    }

    socket.onmessage = (event) => {
      try {
        const result = JSON.parse(event.data)

        if (result.error) {
          console.error('Backend error:', result.error)
          return
        }

        // Ignore acknowledgement messages, if the backend sends any
        if (result.type === 'frame_skipped') {
          return
        }

        const updatedData = {
          version: result.version || '1.0',
          timestamp: result.timestamp || new Date().toISOString(),
          objects: Array.isArray(result.objects) ? result.objects : [],
          movement_warning: result.movement_warning || 'NO WARNING',
          inference_time: result.inference_time,
          directional_obstacles: result.directional_obstacles || {}
        }

        setData(updatedData)

        // Store each backend detection result
        setDetectionHistory(previousHistory => [
          {
            timestamp: updatedData.timestamp,
            objects: updatedData.objects,
            movement_warning: updatedData.movement_warning
          },
          ...previousHistory
        ].slice(0, 50))

      } catch (error) {
        console.error('Error processing backend response:', error)
      }
    }

    socket.onerror = (error) => {
      console.error('WebSocket error:', error)
      setBackendStatus('ERROR')
    }

    socket.onclose = () => {
      console.log('Disconnected from SixthSense backend.')

      if (wsRef.current === socket) {
        wsRef.current = null
        setBackendStatus('DISCONNECTED')
      }
    }

    // Capture and transmit camera frames
    intervalId = setInterval(() => {
      if (
        socket.readyState !== WebSocket.OPEN ||
        video.readyState < 2 ||
        !video.videoWidth ||
        !video.videoHeight ||
        sendingRef.current
      ) {
        return
      }

      sendingRef.current = true

      canvas.width = video.videoWidth
      canvas.height = video.videoHeight

      context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
      )

      canvas.toBlob((blob) => {
        if (blob && socket.readyState === WebSocket.OPEN) {
          socket.send(blob)
        }

        sendingRef.current = false
      }, 'image/jpeg', 0.75)

    }, 250)

    // Cleanup WebSocket and frame transmission
    return () => {
      if (intervalId) {
        clearInterval(intervalId)
      }

      sendingRef.current = false

      if (wsRef.current === socket) {
        wsRef.current = null
      }

      if (
        socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING
      ) {
        socket.close()
      }

      setBackendStatus('DISCONNECTED')
    }
  }, [cameraActive])

  // Release camera resources when component is unmounted
  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach(track => track.stop())
      streamRef.current = null

      if (wsRef.current) {
        wsRef.current.close()
        wsRef.current = null
      }
    }
  }, [])

  // Clear current detection results
  const refreshData = () => {
    setData({
      version: '1.0',
      timestamp: new Date().toISOString(),
      objects: [],
      movement_warning: cameraActive
        ? 'WAITING FOR DETECTION'
        : 'WAITING FOR CAMERA'
    })
  }

  const primaryObject = data.objects.find(obj => obj.is_primary)

  return (
    <div className="app">

      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">S</div>
          <div>
            <h2>SixthSense</h2>
            <span>ASSISTIVE AI</span>
          </div>
        </div>

        <div className="nav-label">MAIN MENU</div>

        {['Overview', 'Detection History', 'System Status'].map(item => (
          <button
            key={item}
            className={`nav-item ${activeTab === item ? 'active' : ''}`}
            onClick={() => setActiveTab(item)}
          >
            {item === 'Overview' ? '◈' : item === 'Detection History' ? '◷' : '⚙'}
            <span>{item}</span>
          </button>
        ))}

        <div className="sidebar-bottom">
          <div className="connection">
            <span className="status-dot"></span>
            <div>
              <strong>System Online</strong>
              <small>Local monitoring mode</small>
            </div>
          </div>
          <p>SixthSense v1.0.0</p>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        <header className="topbar">
          <div>
            <p className="breadcrumb">SIXTHSENSE / DASHBOARD</p>
            <h1>{activeTab}</h1>
          </div>

          <div className="top-actions">
            <span className="live-indicator">
              <span className="status-dot"></span>
              {backendStatus}
            </span>
            <div className="avatar">SS</div>
          </div>
        </header>

        {activeTab === 'Overview' && (
          <>
            <section className="welcome">
              <div>
                <h2>AI Vision Monitoring</h2>
                <p>Real-time obstacle awareness and intelligent navigation assistance.</p>
              </div>
              <button className="refresh-btn" onClick={refreshData}>
                ↻ Clear Data
              </button>
            </section>

            {/* STATISTICS */}
            <section className="stats-grid">
              <div className="stat-card">
                <span>Total Objects</span>
                <h2>{data.objects.length}</h2>
                <small>Detected objects</small>
              </div>

              <div className="stat-card">
                <span>Closest Obstacle</span>
                <h2>{primaryObject?.name || 'None'}</h2>
                <small>{primaryObject?.distance_level || 'UNKNOWN'}</small>
              </div>

              <div className="stat-card">
                <span>Primary Direction</span>
                <h2>{primaryObject?.direction || 'NONE'}</h2>
                <small>Highest priority obstacle</small>
              </div>

              <div className="stat-card warning-card">
                <span>Movement Status</span>
                <h2>{data.movement_warning}</h2>
                <small>Navigation warning</small>
              </div>
            </section>

            {/* CAMERA AND WARNING */}
            <section className="dashboard-grid">

              <div className="panel camera-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Camera Monitoring</h3>
                    <p>Visual detection interface</p>
                  </div>
                  <span className="demo-tag">
                    {cameraActive ? 'LIVE CAMERA' : 'STANDBY'}
                  </span>
                </div>

                <div className="camera-screen">
                  <div className="camera-overlay">
                    <span>CAM 01</span>
                    <span>{cameraActive ? '● LIVE' : '● STANDBY'}</span>
                  </div>

                  {cameraActive && (
                    <video
                      ref={videoRef}
                      className="camera-video"
                      autoPlay
                      muted
                      playsInline
                    />
                  )}

                  {!cameraActive && (
                    <div className="camera-placeholder">
                      <div className="camera-icon">◉</div>
                      <h3>Camera Feed</h3>
                      <p>Start your camera to view live footage</p>
                    </div>
                  )}

                  <div className="camera-footer">
                    <span>AI VISION SYSTEM</span>
                    <span>
                      {cameraActive ? 'CAMERA CONNECTED' : 'WAITING FOR CAMERA'}
                    </span>
                  </div>
                </div>

                <div className="camera-controls">
                  {!cameraActive ? (
                    <button className="start-camera" onClick={startCamera}>
                      ▶ Start Camera
                    </button>
                  ) : (
                    <button className="stop-camera" onClick={stopCamera}>
                      ■ Stop Camera
                    </button>
                  )}

                  {cameraError && (
                    <p className="camera-error">{cameraError}</p>
                  )}
                </div>

                <div className="camera-info">
                  <span>Detection Engine</span>
                  <strong>YOLO + Depth Anything V2</strong>
                </div>
              </div>

              <div className="panel warning-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Movement Alert</h3>
                    <p>Overall navigation status</p>
                  </div>
                  <span className="warning-symbol">!</span>
                </div>

                <div className="warning-display">
                  <span className="warning-label">CURRENT STATUS</span>
                  <h2>{data.movement_warning}</h2>
                  <p>Exercise caution while moving.</p>
                </div>

                <div className="direction-section">
                  <h4>Obstacle Directions</h4>
                  <div className="direction-grid">
                    {['LEFT', 'CENTRE', 'RIGHT'].map(direction => {
                      const detected = data.objects.some(
                        obj => obj.direction === direction
                      )

                      return (
                        <div
                          key={direction}
                          className={`direction-box ${detected ? 'detected' : ''}`}
                        >
                          <span>
                            {direction === 'LEFT'
                              ? '←'
                              : direction === 'RIGHT'
                                ? '→'
                                : '↑'}
                          </span>
                          <small>{direction}</small>
                          <strong>{detected ? 'DETECTED' : 'CLEAR'}</strong>
                        </div>
                      )
                    })}
                  </div>
                </div>
              </div>
            </section>

            {/* DETECTED OBJECTS */}
            <section className="panel objects-panel">
              <div className="panel-heading">
                <div>
                  <h3>Detected Objects</h3>
                  <p>Prioritised obstacle information</p>
                </div>
                <span className="count-tag">
                  {data.objects.length} OBJECTS
                </span>
              </div>

              <div className="table-wrapper">
                <table>
                  <thead>
                    <tr>
                      <th>OBJECT</th>
                      <th>CONFIDENCE</th>
                      <th>DIRECTION</th>
                      <th>DISTANCE</th>
                      <th>PRIORITY</th>
                      <th>RANK</th>
                    </tr>
                  </thead>

                  <tbody>
                    {data.objects.length > 0 ? (
                      data.objects.map((obj, index) => (
                        <tr key={`${obj.name}-${index}`}>
                          <td>
                            <strong>{obj.name}</strong>
                            {obj.is_primary && (
                              <span className="primary-tag">PRIMARY</span>
                            )}
                          </td>
                          <td>
                            {((obj.confidence || 0) * 100).toFixed(0)}%
                          </td>
                          <td>{obj.direction}</td>
                          <td>
                            <span className={`distance ${(obj.distance_level || 'unknown').toLowerCase()}`}>
                              {obj.distance_level || 'UNKNOWN'}
                            </span>
                          </td>
                          <td>{obj.priority_score ?? '—'} / 3</td>
                          <td>#{obj.priority_rank ?? '—'}</td>
                        </tr>
                      ))
                    ) : (
                      <tr>
                        <td colSpan="6">
                          No obstacles detected yet.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            {/* ALERTS */}
            <section className="panel alerts-panel">
              <div className="panel-heading">
                <div>
                  <h3>Detection Alerts</h3>
                  <p>Obstacle-specific notifications</p>
                </div>
              </div>

              {data.objects.length > 0 ? (
                data.objects.map((obj, index) => (
                  <div className="alert-row" key={index}>
                    <span className={`alert-dot ${(obj.distance_level || 'unknown').toLowerCase()}`}></span>
                    <div>
                      <strong>{obj.alert || `${obj.name} detected`}</strong>
                      <p>
                        {obj.name} detected in {obj.direction?.toLowerCase()} direction
                      </p>
                    </div>
                    <span className="alert-rank">
                      #{obj.priority_rank ?? '—'}
                    </span>
                  </div>
                ))
              ) : (
                <p>No active detection alerts.</p>
              )}
            </section>
          </>
        )}

        {/* DETECTION HISTORY */}
        {activeTab === 'Detection History' && (
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Detection History</h3>
                <p>Live detection records from the backend</p>
              </div>
              <span className="count-tag">
                {detectionHistory.length} RECORDS
              </span>
            </div>

            {detectionHistory.length > 0 ? (
              detectionHistory.map((record, index) => (
                <div key={`${record.timestamp}-${index}`}>
                  <div className="alert-row">
                    <span className="status-dot"></span>
                    <div>
                      <strong>
                        {record.movement_warning}
                      </strong>
                      <p>
                        {new Date(record.timestamp).toLocaleTimeString()}
                        {' · '}
                        {record.objects.length} objects detected
                      </p>

                      {record.objects.map((obj, objectIndex) => (
                        <p key={objectIndex}>
                          {obj.name} — {obj.distance_level} — {obj.direction}
                          {' · '}
                          Confidence: {((obj.confidence || 0) * 100).toFixed(0)}%
                        </p>
                      ))}
                    </div>
                  </div>
                </div>
              ))
            ) : (
              <p>No detection history available. Start the camera to begin.</p>
            )}
          </section>
        )}

        {/* SYSTEM STATUS */}
        {activeTab === 'System Status' && (
          <section className="panel">
            <h3>System Information</h3>

            <div className="system-row">
              <span>Dashboard</span>
              <strong>Online</strong>
            </div>

            <div className="system-row">
              <span>Data Source</span>
              <strong>Live Backend</strong>
            </div>

            <div className="system-row">
              <span>Backend API</span>
              <strong>{backendStatus}</strong>
            </div>

            <div className="system-row">
              <span>Camera</span>
              <strong>{cameraActive ? 'Connected' : 'Not Connected'}</strong>
            </div>

            <div className="system-row">
              <span>AI Engine</span>
              <strong>YOLO + Depth Anything V2</strong>
            </div>

            <div className="system-row">
              <span>Data Version</span>
              <strong>{data.version}</strong>
            </div>

            <div className="system-row">
              <span>Detection History</span>
              <strong>{detectionHistory.length} Records</strong>
            </div>
          </section>
        )}

        <footer className="footer">
          <span>© 2026 SixthSense Assistive Technology</span>
          <span>
            Last updated: {new Date(data.timestamp).toLocaleTimeString()}
          </span>
        </footer>

      </main>
    </div>
  )
}

export default App
