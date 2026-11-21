import { NextResponse } from 'next/server';
import {
  createStubContext,
  deleteStubContext,
  listStubContexts,
  type CreateStubContextInput,
} from '@/server/evaluationContexts';

export const dynamic = 'force-dynamic';

export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const dataset = searchParams.get('dataset');
  const contexts = await listStubContexts();
  return NextResponse.json({
    contexts: dataset ? contexts.filter(context => context.dataset === dataset) : contexts,
  });
}

export async function POST(request: Request) {
  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
  }
  try {
    const context = await createStubContext(body as CreateStubContextInput);
    return NextResponse.json({ context });
  } catch (error: any) {
    return NextResponse.json({ error: error?.message || 'Could not create the context' }, { status: 400 });
  }
}

export async function DELETE(request: Request) {
  const { searchParams } = new URL(request.url);
  const id = searchParams.get('id') || '';
  try {
    await deleteStubContext(id);
    return NextResponse.json({ ok: true });
  } catch (error: any) {
    return NextResponse.json({ error: error?.message || 'Could not delete the context' }, { status: 400 });
  }
}
