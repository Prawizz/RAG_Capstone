import { useEffect, useRef, useState } from 'react';
import {
  ArrowUp,
  Bot,
  Building2,
  Check,
  Cpu,
  FileUp,
  Globe,
  Loader2,
  Lock,
  PanelRightOpen,
  Settings,
  ShieldCheck,
  Sparkles,
  User,
  X,
} from 'lucide-react';
import { AnimatePresence, motion } from 'framer-motion';
import type { ChatMessage, CitationItem, LoadedPdfDoc, PersonaId } from '../types/rag';
import type { RagMode } from '../App';
import { PRESET_PROMPTS, PROJECT_SUBTITLE, PROJECT_TITLE } from '../data/demoScenario';
import { PipelineStepper } from './PipelineStepper';
import { MarkdownMessage } from './MarkdownMessage';
import { cn } from '../lib/utils';

interface ChatPaneProps {
  messages: ChatMessage[];
  docs: LoadedPdfDoc[];
  embedderLabel: string;
  ragMode: RagMode;
  onChangeRagMode: (mode: RagMode) => void;
  persona: PersonaId;
  onChangePersona: (persona: PersonaId) => void;
  selectedDocIds: string[];
  onToggleDocFilter: (docId: string) => void;
  onClearDocFilter: () => void;
  isGenerating: boolean;
  isPdfOpen: boolean;
  activeCitationKey: string | null;
  onSendQuery: (query: string) => void;
  onSelectCitation: (citation: CitationItem, occurrenceKey?: string) => void;
  onTogglePdfPane: () => void;
  onUploadPdf: (file: File) => void;
}

const PERSONA_OPTIONS: Array<{
  id: PersonaId;
  label: string;
  badge: string;
  activeClass: string;
}> = [
  {
    id: 'executive',
    label: 'ผู้บริหาร',
    badge: 'Lv.3',
    activeClass: 'bg-rose-50 text-rose-700 border-rose-200 shadow-2xs',
  },
  {
    id: 'staff',
    label: 'พนักงาน',
    badge: 'Lv.2',
    activeClass: 'bg-amber-50 text-amber-800 border-amber-200 shadow-2xs',
  },
  {
    id: 'guest',
    label: 'บุคคลภายนอก',
    badge: 'Lv.1',
    activeClass: 'bg-emerald-50 text-emerald-700 border-emerald-200 shadow-2xs',
  },
];

function levelPillClass(level?: number) {
  if (level === 3) return 'bg-rose-100 text-rose-700';
  if (level === 2) return 'bg-amber-100 text-amber-800';
  return 'bg-emerald-100 text-emerald-700';
}

function LevelIcon({ level }: { level?: number }) {
  if (level === 3) return <Lock className="w-2.5 h-2.5 shrink-0" />;
  if (level === 2) return <Building2 className="w-2.5 h-2.5 shrink-0" />;
  return <Globe className="w-2.5 h-2.5 shrink-0" />;
}

export function ChatPane({
  messages,
  docs,
  embedderLabel,
  ragMode,
  onChangeRagMode,
  persona,
  onChangePersona,
  selectedDocIds,
  onToggleDocFilter,
  onClearDocFilter,
  isGenerating,
  isPdfOpen,
  activeCitationKey,
  onSendQuery,
  onSelectCitation,
  onTogglePdfPane,
  onUploadPdf,
}: ChatPaneProps) {
  const [input, setInput] = useState('');
  const [showSettings, setShowSettings] = useState(false);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isGenerating]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isGenerating) return;
    setInput('');
    onSendQuery(trimmed);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file && file.type === 'application/pdf') {
      onUploadPdf(file);
    }
    e.target.value = '';
  };

  const isEmpty = messages.length === 0;
  const personaLevel = persona === 'executive' ? 3 : persona === 'staff' ? 2 : 1;
  const visiblePresets = PRESET_PROMPTS.filter((p) => personaLevel >= p.minLevel);

  return (
    <div className="flex flex-col h-full bg-white relative overflow-hidden">
      {/* Clean Distraction-Free Top Header */}
      <header className="flex items-center justify-between px-4 sm:px-6 py-2.5 border-b border-slate-100 bg-white/90 backdrop-blur-md z-20 shrink-0 gap-2">
        <div className="flex items-center gap-3 min-w-0">
          <img
            src="/logo-header.svg"
            alt={PROJECT_TITLE}
            className="h-8 w-auto object-contain shrink-0"
          />
          <div className="min-w-0 hidden xl:block">
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold text-slate-900 truncate font-display">
                {PROJECT_TITLE}
              </h1>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-emerald-50 text-emerald-700 border border-emerald-200/70">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                {embedderLabel}
              </span>
            </div>
            <p className="text-[11px] text-slate-500 truncate">{PROJECT_SUBTITLE}</p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {/* Mode Toggle: Real AI vs RAG Test Only (back on main header) */}
          <div
            className="inline-flex items-center p-0.5 rounded-full bg-slate-100 border border-slate-200/80"
            role="group"
            aria-label="RAG Execution Mode"
          >
            <button
              type="button"
              onClick={() => onChangeRagMode('ai_chat')}
              className={cn(
                'inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium transition-all cursor-pointer',
                ragMode === 'ai_chat'
                  ? 'bg-white text-blue-700 shadow-2xs'
                  : 'text-slate-600 hover:text-slate-900'
              )}
              title="ใช้ Gemini AI สังเคราะห์คำตอบแบบ Streaming จากหลักฐานที่ RAG ค้นพบ"
            >
              <Sparkles className="w-3 h-3" />
              <span>ใช้ AI จริง</span>
            </button>
            <button
              type="button"
              onClick={() => onChangeRagMode('rag_only')}
              className={cn(
                'inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium transition-all cursor-pointer',
                ragMode === 'rag_only'
                  ? 'bg-white text-amber-700 shadow-2xs'
                  : 'text-slate-600 hover:text-slate-900'
              )}
              title="ทดสอบระบบ RAG ล้วน (แสดง Chunks ดิบ + คะแนน Rerank/Lexical)"
            >
              <Cpu className="w-3 h-3" />
              <span>ทดสอบ RAG</span>
            </button>
          </div>

          {/* Hidden PDF Upload Input */}
          <input
            ref={fileInputRef}
            type="file"
            accept="application/pdf"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium text-slate-700 bg-[#F0F4F9] hover:bg-slate-200/80 border border-slate-200/70 transition-colors cursor-pointer"
            title="Upload your own PDF file for live Q&A"
          >
            <FileUp className="w-3.5 h-3.5 text-blue-600" />
            <span className="hidden sm:inline">Load Custom PDF</span>
          </button>

          {!isPdfOpen && (
            <button
              type="button"
              onClick={onTogglePdfPane}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 border border-blue-200/80 transition-colors cursor-pointer"
            >
              <PanelRightOpen className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">PDF ({docs.length})</span>
            </button>
          )}

          {/* Neutral Gray Settings Button */}
          <button
            type="button"
            onClick={() => setShowSettings((v) => !v)}
            className={cn(
              'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-full text-xs font-medium border transition-colors cursor-pointer',
              showSettings
                ? 'bg-slate-200 text-slate-900 border-slate-300'
                : 'bg-slate-100 text-slate-600 hover:bg-slate-200/80 hover:text-slate-800 border-slate-200/80'
            )}
            title="ตั้งค่าระบบ (โหมดการทำงาน, สิทธิ์ผู้ใช้ ACL, กรองเอกสาร)"
            aria-label="System Settings"
          >
            <Settings className="w-3.5 h-3.5" />
            <span className="hidden md:inline">ตั้งค่า</span>
          </button>
        </div>
      </header>

      {/* Collapsible Settings Drawer (Hidden by default so main screen stays clean) */}
      <AnimatePresence initial={false}>
        {showSettings && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: 'easeOut' }}
            className="overflow-hidden border-b border-slate-200/80 bg-[#F8FAFC] z-10 shrink-0"
          >
            <div className="px-4 sm:px-6 py-3.5 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  ตั้งค่าสิทธิ์ผู้ใช้และขอบเขตเอกสาร (ACL &amp; Document Scope)
                </span>
                <button
                  type="button"
                  onClick={() => setShowSettings(false)}
                  className="p-1 rounded-md text-slate-400 hover:text-slate-700 hover:bg-slate-200/60 cursor-pointer"
                  aria-label="Close Settings"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>

              {/* 1. ACL Persona Switcher */}
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1 text-[11.5px] font-medium text-slate-600 w-28 shrink-0">
                  <ShieldCheck className="w-3.5 h-3.5 text-slate-500" />
                  สิทธิ์ผู้ใช้ (ACL):
                </span>
                <div className="flex flex-wrap items-center gap-1.5">
                  {PERSONA_OPTIONS.map((p) => {
                    const active = persona === p.id;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => onChangePersona(p.id)}
                        className={cn(
                          'inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium border transition-all cursor-pointer',
                          active
                            ? p.activeClass
                            : 'bg-white text-slate-600 border-slate-200 hover:text-slate-900'
                        )}
                      >
                        <span>{p.label}</span>
                        <span className="text-[10px] opacity-80 font-semibold">{p.badge}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* 3. Document Scope Filter */}
              <div className="flex flex-wrap items-start gap-2">
                <span className="text-[11.5px] font-medium text-slate-600 w-28 shrink-0 pt-1">
                  ขอบเขตเอกสาร:
                </span>
                <div className="flex-1 flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={onClearDocFilter}
                    className={cn(
                      'px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-colors cursor-pointer',
                      selectedDocIds.length === 0
                        ? 'bg-slate-800 text-white border-slate-800'
                        : 'bg-white text-slate-600 border-slate-200 hover:bg-slate-100'
                    )}
                  >
                    ทุกไฟล์ที่สิทธิ์ถึง ({docs.length})
                  </button>
                  {docs.map((doc) => {
                    const selected = selectedDocIds.includes(doc.id);
                    return (
                      <button
                        key={doc.id}
                        type="button"
                        onClick={() => onToggleDocFilter(doc.id)}
                        className={cn(
                          'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-all cursor-pointer',
                          selected
                            ? 'bg-blue-50 text-blue-800 border-blue-300 ring-1 ring-blue-200'
                            : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                        )}
                      >
                        {selected && <Check className="w-3 h-3 text-blue-600 shrink-0" />}
                        <span className="max-w-[160px] truncate">{doc.name}</span>
                        <span
                          className={cn(
                            'inline-flex items-center gap-1 px-1.5 py-0.2 rounded-full text-[9.5px] font-semibold',
                            levelPillClass(doc.securityLevel)
                          )}
                        >
                          <LevelIcon level={doc.securityLevel} />
                          <span>Lv.{doc.securityLevel ?? 1}</span>
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Scrollable Chat Stream */}
      <div className="flex-1 overflow-y-auto px-4 sm:px-6 pt-6 pb-40">
        <div className="mx-auto max-w-[768px]">
          {isEmpty ? (
            <motion.div
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35, ease: 'easeOut' }}
              className="py-10 sm:py-14 text-center"
            >
              <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-blue-50 text-blue-700 text-xs font-medium border border-blue-100 mb-4">
                <Sparkles className="w-3.5 h-3.5" />
                <span>Grounded RAG with Coordinate Bounding Boxes</span>
              </div>
              <h2 className="text-2xl sm:text-3xl font-bold text-slate-900 tracking-tight font-display">
                ถามคำถามจากเอกสาร PDF ของคุณ
              </h2>
              <p className="mt-2.5 text-sm text-slate-500 max-w-lg mx-auto leading-relaxed">
                ทุกคำตอบมาพร้อม <strong className="text-slate-700">Citation Badge</strong>{' '}
                ที่คลิกเพื่อเปิดหน้า PDF จริงและไฮไลต์กรอบสีเหลืองตรงบรรทัดต้นฉบับทันที
                หรืออัปโหลดไฟล์ PDF ใหม่เพื่อทดสอบสดได้ตลอดเวลา
              </p>

              {/* Visible Docs under current Persona */}
              <div className="mt-6 flex flex-wrap items-center justify-center gap-2">
                {docs.map((doc) => (
                  <button
                    key={doc.id}
                    type="button"
                    onClick={onTogglePdfPane}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#F0F4F9] hover:bg-slate-200/70 text-xs text-slate-700 border border-slate-200/60 transition-colors cursor-pointer"
                  >
                    <span
                      className={cn(
                        'inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[10px] font-semibold',
                        levelPillClass(doc.securityLevel)
                      )}
                    >
                      <LevelIcon level={doc.securityLevel} />
                      <span>Lv.{doc.securityLevel ?? 1}</span>
                    </span>
                    <span className="font-medium">{doc.name}</span>
                    <span className="text-slate-400">({doc.numPages} หน้า)</span>
                  </button>
                ))}
              </div>
            </motion.div>
          ) : (
            <div className="space-y-6">
              {messages.map((msg) => (
                <motion.div
                  key={msg.id}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.25 }}
                  className={cn(
                    'flex gap-3.5',
                    msg.role === 'user' ? 'justify-end' : 'justify-start'
                  )}
                >
                  {msg.role === 'assistant' && (
                    <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white flex items-center justify-center shrink-0 mt-0.5 shadow-xs">
                      {msg.isStreaming ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                      ) : (
                        <Bot className="w-4 h-4" />
                      )}
                    </div>
                  )}

                  <div
                    className={cn(
                      'min-w-0',
                      msg.role === 'user'
                        ? 'max-w-[82%] rounded-2xl rounded-tr-sm px-4 py-3 bg-[#F0F4F9] text-slate-900 text-[14.5px] leading-relaxed border border-slate-200/60'
                        : 'flex-1'
                    )}
                  >
                    {msg.role === 'assistant' ? (
                      <div>
                        {msg.pipelineSteps && msg.pipelineSteps.length > 0 && (
                          <PipelineStepper steps={msg.pipelineSteps} />
                        )}
                        {msg.content ? (
                          <MarkdownMessage
                            messageId={msg.id}
                            content={msg.content}
                            citations={msg.citations}
                            activeCitationKey={activeCitationKey}
                            isStreaming={msg.isStreaming}
                            onSelectCitation={onSelectCitation}
                          />
                        ) : (
                          <div className="rounded-xl border border-slate-200/80 bg-[#F8FAFC] px-4 py-3 text-xs text-slate-600 flex items-center gap-2">
                            <span className="inline-block w-2 h-2 rounded-full bg-blue-500 animate-ping" />
                            <span>
                              กำลังค้นหา Hybrid Vector &amp; สแกนพิกัดในเอกสาร...
                            </span>
                          </div>
                        )}
                      </div>
                    ) : (
                      <p className="whitespace-pre-wrap">{msg.content}</p>
                    )}
                  </div>

                  {msg.role === 'user' && (
                    <div className="w-8 h-8 rounded-xl bg-slate-800 text-white flex items-center justify-center shrink-0 mt-0.5">
                      <User className="w-4 h-4" />
                    </div>
                  )}
                </motion.div>
              ))}
              <div ref={scrollEndRef} />
            </div>
          )}
        </div>
      </div>

      {/* Bottom Floating Input Zone */}
      <div className="absolute bottom-0 inset-x-0 pointer-events-none bg-gradient-to-t from-white via-white/95 to-transparent pt-6 pb-4 px-4 sm:px-6">
        <div className="mx-auto max-w-[768px] pointer-events-auto space-y-2">
          {/* Preset Prompt Chips (filtered by current ACL persona level) */}
          <div className="flex flex-wrap items-center gap-1.5">
            {visiblePresets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                disabled={isGenerating}
                onClick={() => onSendQuery(preset.query)}
                className="group inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11.5px] bg-white/90 hover:bg-blue-50/90 text-slate-700 hover:text-blue-700 border border-slate-200/90 hover:border-blue-300 shadow-2xs transition-all cursor-pointer disabled:opacity-50"
              >
                <span className="px-1.5 py-0.5 rounded-full text-[10px] font-semibold bg-slate-100 group-hover:bg-blue-100 text-slate-600 group-hover:text-blue-700">
                  {preset.tag}
                </span>
                <span className="truncate max-w-[230px] sm:max-w-[280px]">
                  {preset.label}
                </span>
              </button>
            ))}
          </div>

          {/* Pill-Shaped Floating Prompt Bar */}
          <form
            onSubmit={handleSubmit}
            className="flex items-center gap-2 rounded-full border border-slate-200/90 bg-white/80 backdrop-blur-md pl-5 pr-2 py-2 shadow-[0_8px_30px_rgb(0,0,0,0.06)] focus-within:border-blue-400 focus-within:ring-2 focus-within:ring-blue-100 transition-all"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="ถามคำถาม หรือถามต่อจากบริบทเดิมได้เลย..."
              className="flex-1 bg-transparent text-sm text-slate-800 placeholder:text-slate-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={!input.trim() || isGenerating}
              className="flex items-center justify-center w-9 h-9 rounded-full bg-blue-600 hover:bg-blue-700 disabled:bg-slate-200 text-white disabled:text-slate-400 transition-colors cursor-pointer shrink-0"
              title="Send Question"
            >
              <ArrowUp className="w-4 h-4" />
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
