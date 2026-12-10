import { NextResponse } from 'next/server'

// Lists the documents ingested in the Pramana Python API.
const RAG_API_URL = process.env.RAG_API_URL ?? 'http://localhost:8000'

export const dynamic = 'force-dynamic'

export async function GET() {
  try {
    const response = await fetch(`${RAG_API_URL}/documents`, { cache: 'no-store' })
    if (!response.ok) {
      return NextResponse.json({ error: `API returned ${response.status}` }, { status: 502 })
    }
    return NextResponse.json(await response.json())
  } catch {
    return NextResponse.json({ error: 'Could not reach the Pramana API' }, { status: 502 })
  }
}
