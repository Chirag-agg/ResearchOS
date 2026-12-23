import { SiteHeader } from "@/components/layout/SiteHeader";
import { ResearchWorkspace } from "@/components/research/ResearchWorkspace";

interface SessionPageProps {
  params: Promise<{
    sessionId: string;
  }>;
}

export default async function SessionPage({ params }: SessionPageProps) {
  const { sessionId } = await params;

  return (
    <>
      <SiteHeader />
      <main className="mx-auto w-full max-w-[1500px] px-4 py-8 sm:px-8">
        <ResearchWorkspace sessionId={sessionId} />
      </main>
    </>
  );
}
