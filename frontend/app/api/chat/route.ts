import { NextRequest, NextResponse } from 'next/server'

// Proxies chat questions to the Pramana Python API (service/src/powermind_rag/api.py).
const RAG_API_URL = process.env.RAG_API_URL ?? 'http://localhost:8000'

export async function POST(request: NextRequest) {
  try {
    const { message, documentId } = await request.json()
    if (!message || typeof message !== 'string') {
      return NextResponse.json({ error: 'Message is required' }, { status: 400 })
    }

    const response = await fetch(`${RAG_API_URL}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: message, document_id: documentId ?? null }),
    })
    if (!response.ok) {
      return NextResponse.json({ error: `RAG API error ${response.status}` }, { status: 502 })
    }

    const data = await response.json()
    return NextResponse.json({
      message: data.answer,
      sources: data.citations,
      pages: data.pages ?? [],
      trace: data.trace,
      timestamp: new Date().toISOString(),
    })
  } catch (error) {
    console.error('Chat API error:', error)
    return NextResponse.json({ error: 'Could not reach the Pramana API' }, { status: 502 })
  }
}
