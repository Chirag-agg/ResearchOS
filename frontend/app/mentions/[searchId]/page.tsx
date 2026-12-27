import { recordedMentionIds } from "@/lib/recorded";
import { SiteHeader } from "@/components/layout/SiteHeader";
import { MentionResultsView } from "@/components/mentions/MentionResultsView";

interface MentionSearchPageProps {
  params: Promise<{ searchId: string }>;
}

export function generateStaticParams() {
  return recordedMentionIds().map((searchId) => ({ searchId }));
}

export default async function MentionSearchPage({ params }: MentionSearchPageProps) {
  const { searchId } = await params;

  return (
    <>
      <SiteHeader />
      <main className="mx-auto w-full max-w-[1500px] px-4 py-8 sm:px-8">
        <MentionResultsView searchId={searchId} />
      </main>
    </>
  );
}
