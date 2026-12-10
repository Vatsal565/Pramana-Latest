import { NextRequest, NextResponse } from 'next/server'

// Forwards PDF uploads to the Pramana Python API, which runs ingestion
// (PyMuPDF text + GLM-OCR tables + VLM page analysis -> chunks -> Pinecone).
const RAG_API_URL = process.env.RAG_API_URL ?? 'http://localhost:8000'
const MAX_SIZE = 50 * 1024 * 1024

export async function POST(request: NextRequest) {
  try {
    const formData = await request.formData()
    const file = formData.get('file') as File | null
    if (!file) {
      return NextResponse.json({ error: 'File is required' }, { status: 400 })
    }
    if (file.type !== 'application/pdf') {
      return NextResponse.json({ error: 'Only PDF files are supported' }, { status: 400 })
    }
    if (file.size > MAX_SIZE) {
      return NextResponse.json({ error: 'File size exceeds 50 MB limit' }, { status: 400 })
    }

    const upstream = new FormData()
    upstream.append('file', file, file.name)
    const response = await fetch(`${RAG_API_URL}/ingest`, { method: 'POST', body: upstream })
    if (!response.ok) {
      return NextResponse.json({ error: `Ingestion failed (${response.status})` }, { status: 502 })
    }

    const report = await response.json()
    return NextResponse.json({
      filename: file.name,
      size: file.size,
      uploadedAt: new Date().toISOString(),
      status: 'indexed',
      report,
    })
  } catch (error) {
    console.error('Upload API error:', error)
    return NextResponse.json({ error: 'Could not reach the Pramana API' }, { status: 502 })
  }
}
