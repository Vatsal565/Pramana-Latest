import { NextResponse } from 'next/server'

// Streams an ingested document's original PDF from the Pramana Python API for the preview pane.
const RAG_API_URL = process.env.RAG_API_URL ?? 'http://localhost:8000'

export async function GET(_request: Request, { params }: { params: { id: string } }) {
  try {
    const response = await fetch(`${RAG_API_URL}/documents/${encodeURIComponent(params.id)}/pdf`, {
      cache: 'no-store',
    })
    if (!response.ok || !response.body) {
      return NextResponse.json({ error: 'PDF not available for this document' }, { status: response.status || 502 })
    }
    return new NextResponse(response.body, {
      headers: {
        'Content-Type': 'application/pdf',
        'Content-Disposition': response.headers.get('content-disposition') ?? 'inline',
      },
    })
  } catch {
    return NextResponse.json({ error: 'Could not reach the Pramana API' }, { status: 502 })
  }
}
