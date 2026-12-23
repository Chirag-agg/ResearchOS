"use client";

interface SourceSearchProps {
    value: string;
    onChange: (value: string) => void;
}

export function SourceSearch({ value, onChange }: SourceSearchProps) {
    return (
        <label className="flex items-center gap-3 rounded-xl border border-line bg-surface px-4 py-3 text-sm text-ink ">
            <span className="text-ink-soft">Search</span>
            <input
                value={value}
                onChange={(event) => onChange(event.target.value)}
                placeholder="title, domain, url, claim text"
                className="w-full bg-transparent text-sm text-ink outline-none placeholder:text-ink-soft"
            />
        </label>
    );
}