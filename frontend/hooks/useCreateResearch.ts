"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { ApiError, createResearch } from "@/lib/api";
import { toast } from "@/hooks/use-toast";
import { pushWithTransition } from "@/lib/transition";
import type { CreateResearchRequest, ResearchSession } from "@/types/research";

function getErrorToastContent(error: unknown): {
  title: string;
  description: string;
} {
  if (error instanceof ApiError) {
    switch (error.code) {
      case "offline":
        return {
          title: "Backend offline",
          description: error.message,
        };
      case "timeout":
        return {
          title: "Request timed out",
          description: error.message,
        };
      case "invalid_response":
        return {
          title: "Invalid response",
          description: error.message,
        };
      default:
        return {
          title: "Research failed",
          description: error.message,
        };
    }
  }

  return {
    title: "Unknown error",
    description:
      "Something went wrong while creating your research session. Please try again.",
  };
}

export function useCreateResearch() {
  const router = useRouter();
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (payload: CreateResearchRequest) => createResearch(payload),
    onSuccess: (data) => {
      // The next screen can show the question at once instead of loading it
      queryClient.setQueryData<ResearchSession>(["session", data.session_id], {
        id: data.session_id,
        question: data.question,
        status: "running",
        created_at: new Date().toISOString(),
      });
      pushWithTransition(router, `/research/${data.session_id}`);
    },
    onError: (error) => {
      const content = getErrorToastContent(error);
      toast({
        variant: "destructive",
        title: content.title,
        description: content.description,
      });
    },
  });
}
