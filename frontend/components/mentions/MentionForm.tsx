"use client";

import { useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import { useMutation } from "@tanstack/react-query";
import { Loader2, Search } from "lucide-react";
import { Button } from "@/components/ui/button";
import { toast } from "@/hooks/use-toast";
import { startMentionSearch } from "@/lib/api";
import { cn } from "@/lib/utils";
import { MENTION_DEPTHS, type MentionDepth } from "@/types/mentions";

const inputClass =
  "glass-input h-12 w-full px-4 text-base outline-none placeholder:text-muted-foreground focus-visible:ring-2 focus-visible:ring-ring";

export function MentionForm() {
  const router = useRouter();
  const [term, setTerm] = useState("");
  const [aliases, setAliases] = useState("");
  const [depth, setDepth] = useState<MentionDepth>("deep");

  const { mutate, isPending } = useMutation({
    mutationFn: startMentionSearch,
    onSuccess: (search) => router.push(`/mentions/${search.id}`),
    onError: (error) =>
      toast({
        variant: "destructive",
        title: "Could not start the search",
        description: error.message,
      }),
  });

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (term.trim().length < 2 || isPending) return;
    mutate({
      term: term.trim(),
      aliases: aliases
        .split(",")
        .map((name) => name.trim())
        .filter(Boolean)
        .slice(0, 5),
      depth,
    });
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <div className="space-y-2">
        <label htmlFor="mention-term" className="text-sm font-medium">
          Name or phrase
        </label>
        <input
          id="mention-term"
          value={term}
          onChange={(event) => setTerm(event.target.value)}
          placeholder="ResNet"
          maxLength={200}
          className={inputClass}
        />
      </div>

      <div className="space-y-2">
        <label htmlFor="mention-aliases" className="text-sm font-medium">
          Other names <span className="text-muted-foreground">(optional, up to 5)</span>
        </label>
        <input
          id="mention-aliases"
          value={aliases}
          onChange={(event) => setAliases(event.target.value)}
          placeholder="residual neural network, deep residual learning"
          className={inputClass}
        />
        <p className="text-xs text-muted-foreground">
          Separate with commas. A page with any of these names counts as a mention.
        </p>
      </div>

      <fieldset className="space-y-2">
        <legend className="mb-2 text-sm font-medium">How deep to search</legend>
        <div className="grid gap-3 sm:grid-cols-3">
          {MENTION_DEPTHS.map((option) => (
            <label
              key={option.id}
              className={cn(
                "cursor-pointer rounded-xl border p-3 transition-colors has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-ring",
                depth === option.id
                  ? "border-primary bg-primary/10"
                  : "border-white/10 bg-white/5 hover:bg-white/10"
              )}
            >
              <input
                type="radio"
                name="depth"
                value={option.id}
                checked={depth === option.id}
                onChange={() => setDepth(option.id)}
                className="sr-only"
              />
              <span className="block text-sm font-medium">{option.label}</span>
              <span className="block text-xs text-muted-foreground">{option.description}</span>
            </label>
          ))}
        </div>
      </fieldset>

      <Button
        type="submit"
        size="xl"
        className="w-full"
        disabled={term.trim().length < 2 || isPending}
      >
        {isPending ? <Loader2 className="animate-spin" /> : <Search />}
        Find mentions
      </Button>
    </form>
  );
}
