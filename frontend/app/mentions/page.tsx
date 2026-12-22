import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { GradientBackground } from "@/components/layout/GradientBackground";
import { MentionForm } from "@/components/mentions/MentionForm";
import { RecentMentionSearches } from "@/components/mentions/RecentMentionSearches";

export default function MentionsPage() {
  return (
    <GradientBackground>
      <main className="mx-auto flex min-h-screen w-full max-w-3xl flex-col gap-8 px-4 py-12 sm:px-6">
        <header className="space-y-3">
          <Link
            href="/"
            className="inline-flex items-center gap-2 text-sm text-muted-foreground hover:text-foreground"
          >
            <ArrowLeft className="h-4 w-4" />
            Research
          </Link>
          <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
            Find every mention
          </h1>
          <p className="text-muted-foreground">
            Searches many ways, goes deep into the results, and opens each page to check that the
            term is there. It finds what search engines have indexed, so it can&apos;t list every
            website.
          </p>
        </header>

        <section className="glass-card p-6 sm:p-8">
          <MentionForm />
        </section>

        <RecentMentionSearches />
      </main>
    </GradientBackground>
  );
}
