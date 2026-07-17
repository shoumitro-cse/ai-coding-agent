// extensions/vscode/src/extension.ts — `AgentExtension`. Skeleton.
import * as vscode from "vscode";
import { spawn } from "child_process";

export class AgentExtension {
  constructor(private context: vscode.ExtensionContext) {}

  activate(): void {
    this.context.subscriptions.push(
      vscode.commands.registerCommand("codingAgent.run", () => this.runTask()),
    );
  }

  private async runTask(): Promise<void> {
    const task = await vscode.window.showInputBox({ prompt: "Task for the coding agent" });
    if (!task) return;
    const cwd = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? process.cwd();
    const proc = spawn("agent", [task, "-C", cwd], { stdio: ["ignore", "pipe", "pipe"] });
    const out = vscode.window.createOutputChannel("Coding Agent");
    out.show(true);
    proc.stdout.on("data", (d) => out.append(d.toString()));
    proc.stderr.on("data", (d) => out.append(d.toString()));
    proc.on("close", (code) => out.appendLine(`\n[agent exited with ${code}]`));
  }
}

export function activate(ctx: vscode.ExtensionContext) { new AgentExtension(ctx).activate(); }
export function deactivate() {}
