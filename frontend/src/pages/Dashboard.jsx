import { useCallback, useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'

const API_BASE = 'http://127.0.0.1:8000'

function Dashboard() {
  const navigate = useNavigate()
  const username = localStorage.getItem('attendance_user') || 'admin'

  const [attendanceData, setAttendanceData] = useState({
    summary: {
      total_students: 0,
      present_today: 0,
      absent_today: 0,
      attendance_rate: 0,
      total_records: 0,
      target_date: '',
    },
    available_dates: [],
    student_summary: [],
    records: [],
  })
  const [periodsInfo, setPeriodsInfo] = useState({
    current_period: null,
    periods: [],
  })
  const [pipelineStatus, setPipelineStatus] = useState({
    running: false,
    starting: false,
    detector: 'yolo',
    test_mode: false,
    total_frames: 0,
    total_detections: 0,
    present_records: 0,
    active_period: null,
    present_students: [],
    active_faces: [],
    last_error: null,
    available_detectors: ['haar', 'mediapipe', 'holistic', 'yolo'],
  })

  const [selectedDetector, setSelectedDetector] = useState('yolo')
  const [testMode, setTestMode] = useState(false)
  const [filterDate, setFilterDate] = useState('')
  const [filterPeriod, setFilterPeriod] = useState('')
  const [backendError, setBackendError] = useState('')
  const [actionLoading, setActionLoading] = useState(false)

  const fetchDashboardData = useCallback(async () => {
    try {
      const params = new URLSearchParams()
      if (filterDate) params.set('date', filterDate)
      if (filterPeriod) params.set('period', filterPeriod)
      const query = params.toString() ? `?${params.toString()}` : ''

      const [attRes, perRes, pipeRes] = await Promise.all([
        fetch(`${API_BASE}/api/attendance${query}`),
        fetch(`${API_BASE}/api/periods`),
        fetch(`${API_BASE}/api/pipeline/status`),
      ])

      if (!attRes.ok || !perRes.ok || !pipeRes.ok) {
        throw new Error('Backend returned an error response')
      }

      const [attJson, perJson, pipeJson] = await Promise.all([
        attRes.json(),
        perRes.json(),
        pipeRes.json(),
      ])

      setAttendanceData(attJson)
      setPeriodsInfo(perJson)
      setPipelineStatus(pipeJson)
      setBackendError('')
    } catch {
      setBackendError('Cannot connect to backend at http://127.0.0.1:8000')
    }
  }, [filterDate, filterPeriod])

  useEffect(() => {
    fetchDashboardData()
    const interval = setInterval(fetchDashboardData, 3000)
    return () => clearInterval(interval)
  }, [fetchDashboardData])

  const handleStartPipeline = async () => {
    setActionLoading(true)
    try {
      const res = await fetch(`${API_BASE}/api/pipeline/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          detector: selectedDetector,
          test_mode: testMode,
          camera_index: 0,
        }),
      })
      const data = await res.json()
      if (data.status) {
        setPipelineStatus((prev) => ({ ...prev, ...data.status }))
      }
      setTimeout(fetchDashboardData, 800)
    } catch {
      setBackendError('Failed to start attendance pipeline')
    } finally {
      setActionLoading(false)
    }
  }

  const handleStopPipeline = async () => {
    setActionLoading(true)
    try {
      const res = await fetch(`${API_BASE}/api/pipeline/stop`, {
        method: 'POST',
      })
      const data = await res.json()
      if (data.status) {
        setPipelineStatus((prev) => ({ ...prev, ...data.status }))
      }
      await fetchDashboardData()
    } catch {
      setBackendError('Failed to stop attendance pipeline')
    } finally {
      setActionLoading(false)
    }
  }

  const handleLogout = () => {
    localStorage.removeItem('attendance_user')
    navigate('/')
  }

  const { summary, student_summary: studentSummary, records, available_dates: availableDates } =
    attendanceData
  const isPipelineActive = pipelineStatus.running || pipelineStatus.starting

  return (
    <div className="min-h-screen bg-gray-100 p-6 md:p-8">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 bg-white p-6 rounded-xl shadow-sm">
          <div>
            <h1 className="text-2xl md:text-3xl font-bold text-gray-800">
              Attendance Dashboard
            </h1>
            <p className="text-gray-500 text-sm mt-1">
              Automated Student Attendance System &middot; Signed in as{' '}
              <span className="font-semibold text-gray-700">{username}</span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <span
              className={`px-3 py-1.5 rounded-full text-xs font-semibold ${
                periodsInfo.current_period
                  ? 'bg-green-100 text-green-800'
                  : 'bg-gray-100 text-gray-600'
              }`}
            >
              {periodsInfo.current_period
                ? `Active: ${periodsInfo.current_period.name} (${periodsInfo.current_period.start} - ${periodsInfo.current_period.end})`
                : 'No Active Class Period'}
            </span>

            <a
              href={`${API_BASE}/api/attendance/export`}
              className="px-4 py-2 rounded-lg bg-indigo-600 text-white text-sm font-medium hover:bg-indigo-700 transition"
            >
              Export CSV
            </a>

            <button
              onClick={fetchDashboardData}
              className="px-4 py-2 rounded-lg bg-gray-200 text-gray-700 text-sm font-medium hover:bg-gray-300 transition"
            >
              Refresh
            </button>

            <button
              onClick={handleLogout}
              className="px-4 py-2 rounded-lg bg-red-50 text-red-600 text-sm font-medium hover:bg-red-100 transition"
            >
              Logout
            </button>
          </div>
        </div>

        {backendError && (
          <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-xl text-sm">
            {backendError}
          </div>
        )}

        {/* KPI Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          <div className="bg-white p-6 rounded-xl shadow-sm">
            <p className="text-gray-500 text-sm">Total Students</p>
            <h2 className="text-3xl font-bold text-gray-800 mt-2">
              {summary.total_students}
            </h2>
          </div>

          <div className="bg-white p-6 rounded-xl shadow-sm">
            <p className="text-gray-500 text-sm">
              Present ({summary.target_date || 'Today'})
            </p>
            <h2 className="text-3xl font-bold text-green-600 mt-2">
              {summary.present_today}
            </h2>
          </div>

          <div className="bg-white p-6 rounded-xl shadow-sm">
            <p className="text-gray-500 text-sm">
              Absent ({summary.target_date || 'Today'})
            </p>
            <h2 className="text-3xl font-bold text-red-600 mt-2">
              {summary.absent_today}
            </h2>
          </div>

          <div className="bg-white p-6 rounded-xl shadow-sm">
            <p className="text-gray-500 text-sm">Attendance Rate</p>
            <h2 className="text-3xl font-bold text-indigo-600 mt-2">
              {summary.attendance_rate}%
            </h2>
          </div>
        </div>

        {/* Live Camera & Pipeline Control */}
        <div className="bg-white p-6 rounded-xl shadow-sm space-y-4">
          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
            <div>
              <h2 className="text-xl font-bold text-gray-800">
                Live Attendance Pipeline
              </h2>
              <p className="text-gray-500 text-sm">
                Start the webcam face detection, recognition, and liveness
                pipeline directly from the dashboard.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <select
                value={selectedDetector}
                disabled={isPipelineActive}
                onChange={(e) => setSelectedDetector(e.target.value)}
                className="px-3 py-2 rounded-lg border border-gray-300 text-sm bg-white disabled:bg-gray-100"
              >
                {(pipelineStatus.available_detectors || []).map((det) => (
                  <option key={det} value={det}>
                    Detector: {det.toUpperCase()}
                  </option>
                ))}
              </select>

              <label className="flex items-center gap-2 text-sm text-gray-700 bg-gray-50 px-3 py-2 rounded-lg border border-gray-200">
                <input
                  type="checkbox"
                  checked={testMode}
                  disabled={isPipelineActive}
                  onChange={(e) => setTestMode(e.target.checked)}
                />
                Test Mode (Temp CSV)
              </label>

              {!isPipelineActive ? (
                <button
                  onClick={handleStartPipeline}
                  disabled={actionLoading}
                  className="px-5 py-2 rounded-lg bg-green-600 text-white text-sm font-semibold hover:bg-green-700 transition disabled:opacity-60"
                >
                  {actionLoading ? 'Starting...' : 'Start Camera Pipeline'}
                </button>
              ) : (
                <button
                  onClick={handleStopPipeline}
                  disabled={actionLoading}
                  className="px-5 py-2 rounded-lg bg-red-600 text-white text-sm font-semibold hover:bg-red-700 transition disabled:opacity-60"
                >
                  {actionLoading ? 'Stopping...' : 'Stop Pipeline'}
                </button>
              )}
            </div>
          </div>

          {pipelineStatus.last_error && (
            <div className="bg-amber-50 border border-amber-200 text-amber-800 px-4 py-3 rounded-lg text-sm">
              Pipeline notice: {pipelineStatus.last_error}
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-start">
            <div className="lg:col-span-2 bg-gray-900 rounded-xl overflow-hidden flex items-center justify-center min-h-[280px]">
              {pipelineStatus.running ? (
                <img
                  src={`${API_BASE}/api/pipeline/video_feed`}
                  alt="Live Attendance Feed"
                  className="w-full max-h-[420px] object-contain"
                />
              ) : (
                <div className="text-gray-400 text-sm p-8 text-center">
                  {pipelineStatus.starting
                    ? 'Initializing detector, recognition, and webcam...'
                    : 'Camera pipeline is stopped. Click "Start Camera Pipeline" to begin.'}
                </div>
              )}
            </div>

            <div className="bg-gray-50 rounded-xl p-4 space-y-3 border border-gray-200">
              <h3 className="font-semibold text-gray-800 text-sm">
                Pipeline Telemetry
              </h3>
              <div className="text-sm space-y-1.5 text-gray-600">
                <div className="flex justify-between">
                  <span>Status:</span>
                  <span className="font-semibold text-gray-800">
                    {pipelineStatus.running
                      ? 'Running'
                      : pipelineStatus.starting
                      ? 'Starting'
                      : 'Stopped'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>Detector:</span>
                  <span className="font-semibold text-gray-800 uppercase">
                    {pipelineStatus.detector}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>Frames Processed:</span>
                  <span className="font-semibold text-gray-800">
                    {pipelineStatus.total_frames}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>Total Detections:</span>
                  <span className="font-semibold text-gray-800">
                    {pipelineStatus.total_detections}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>New Present Marked:</span>
                  <span className="font-semibold text-green-700">
                    {pipelineStatus.present_records}
                  </span>
                </div>
              </div>

              {pipelineStatus.active_faces &&
                pipelineStatus.active_faces.length > 0 && (
                  <div className="pt-2 border-t border-gray-200">
                    <p className="text-xs font-semibold text-gray-500 uppercase mb-2">
                      Active Faces
                    </p>
                    <div className="space-y-1.5">
                      {pipelineStatus.active_faces.map((face, idx) => (
                        <div
                          key={`${face.track_id}-${idx}`}
                          className="text-xs bg-white p-2 rounded border border-gray-200 flex justify-between items-center"
                        >
                          <span className="font-medium text-gray-800">
                            {face.student_name || 'Unknown'} (
                            {face.student_id || 'N/A'})
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded font-semibold ${
                              face.attendance_ready
                                ? 'bg-green-100 text-green-700'
                                : face.liveness_status === 'SPOOF'
                                ? 'bg-red-100 text-red-700'
                                : 'bg-yellow-100 text-yellow-700'
                            }`}
                          >
                            {face.liveness_status}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
            </div>
          </div>
        </div>

        {/* Student Attendance Summary */}
        <div className="bg-white p-6 rounded-xl shadow-sm">
          <h2 className="text-xl font-bold text-gray-800 mb-4">
            Student Attendance Summary
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-gray-200 text-gray-500">
                  <th className="py-3 px-4">USN</th>
                  <th className="py-3 px-4">Student Name</th>
                  <th className="py-3 px-4">Total Classes</th>
                  <th className="py-3 px-4">Present</th>
                  <th className="py-3 px-4">Absent</th>
                  <th className="py-3 px-4">Attendance %</th>
                </tr>
              </thead>
              <tbody>
                {studentSummary.map((student) => (
                  <tr
                    key={student.usn}
                    className="border-b border-gray-100 hover:bg-gray-50"
                  >
                    <td className="py-3 px-4 font-mono font-semibold text-gray-800">
                      {student.usn}
                    </td>
                    <td className="py-3 px-4 text-gray-700">{student.name}</td>
                    <td className="py-3 px-4 text-gray-700">
                      {student.total_classes}
                    </td>
                    <td className="py-3 px-4 text-green-600 font-semibold">
                      {student.present}
                    </td>
                    <td className="py-3 px-4 text-red-600 font-semibold">
                      {student.absent}
                    </td>
                    <td className="py-3 px-4 font-semibold text-indigo-600">
                      {student.percentage}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Attendance Records Table */}
        <div className="bg-white p-6 rounded-xl shadow-sm space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <h2 className="text-xl font-bold text-gray-800">
              Attendance Records ({records.length})
            </h2>

            <div className="flex flex-wrap gap-3">
              <select
                value={filterDate}
                onChange={(e) => setFilterDate(e.target.value)}
                className="px-3 py-2 rounded-lg border border-gray-300 text-sm bg-white"
              >
                <option value="">All Dates</option>
                {availableDates.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>

              <select
                value={filterPeriod}
                onChange={(e) => setFilterPeriod(e.target.value)}
                className="px-3 py-2 rounded-lg border border-gray-300 text-sm bg-white"
              >
                <option value="">All Periods</option>
                {periodsInfo.periods.map((p) => (
                  <option key={p.name} value={p.name}>
                    {p.name} ({p.start} - {p.end})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-gray-200 text-gray-500">
                  <th className="py-3 px-4">Date</th>
                  <th className="py-3 px-4">Period</th>
                  <th className="py-3 px-4">USN</th>
                  <th className="py-3 px-4">Name</th>
                  <th className="py-3 px-4">Marked Time</th>
                  <th className="py-3 px-4">Status</th>
                </tr>
              </thead>
              <tbody>
                {records.length === 0 ? (
                  <tr>
                    <td
                      colSpan={6}
                      className="py-6 text-center text-gray-400"
                    >
                      No attendance records found yet. Run the attendance
                      pipeline during an active class period to record
                      attendance.
                    </td>
                  </tr>
                ) : (
                  records.map((row, idx) => (
                    <tr
                      key={`${row.USN}-${row.Date}-${row.Period}-${idx}`}
                      className="border-b border-gray-100 hover:bg-gray-50"
                    >
                      <td className="py-3 px-4 text-gray-700">{row.Date}</td>
                      <td className="py-3 px-4 text-gray-700">
                        {row.Period} ({row.Start_Time}-{row.End_Time})
                      </td>
                      <td className="py-3 px-4 font-mono font-semibold text-gray-800">
                        {row.USN}
                      </td>
                      <td className="py-3 px-4 text-gray-700">{row.Name}</td>
                      <td className="py-3 px-4 text-gray-600">
                        {row.Marked_Time}
                      </td>
                      <td className="py-3 px-4">
                        <span
                          className={`px-2.5 py-1 rounded-full text-xs font-semibold ${
                            row.Status === 'Present'
                              ? 'bg-green-100 text-green-700'
                              : 'bg-red-100 text-red-700'
                          }`}
                        >
                          {row.Status}
                        </span>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  )
}

export default Dashboard
