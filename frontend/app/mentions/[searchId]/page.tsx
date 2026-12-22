import { GradientBackground } from "@/components/layout/GradientBackground";
import { MentionResultsView } from "@/components/mentions/MentionResultsView";

interface MentionSearchPageProps {
  params: Promise<{ searchId: string }>;
}

export default async function MentionSearchPage({ params }: MentionSearchPageProps) {
  const { searchId } = await params;

  return (
    <GradientBackground>
      <main className="mx-auto min-h-screen w-full max-w-5xl px-4 py-12 sm:px-6">
        <MentionResultsView searchId={searchId} />
      </main>
    </GradientBackground>
  );
}
