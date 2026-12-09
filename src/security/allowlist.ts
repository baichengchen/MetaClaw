/**
 * Allowlist system for MetaClaw channels.
 * Controls who can send commands via WhatsApp/Telegram/WeChat.
 */

export type ChannelName = "whatsapp" | "telegram" | "wechat";

export type AllowlistConfig = {
  whatsapp: string[];   // E.164 numbers
  telegram: number[];   // user IDs
  wechat: string[];     // contact names
  requireAuth: boolean; // if true, reject unauthorized users
};

const DEFAULT_ALLOWLIST_CONFIG: AllowlistConfig = {
  whatsapp: [],
  telegram: [],
  wechat: [],
  requireAuth: false,
};

export class ChannelAllowlist {
  private config: AllowlistConfig;

  constructor(config?: Partial<AllowlistConfig>) {
    this.config = { ...DEFAULT_ALLOWLIST_CONFIG, ...config };
  }

  /** Check whether a given identifier is allowed on the specified channel. */
  isAllowed(channel: ChannelName, identifier: string | number): boolean {
    if (!this.config.requireAuth) return true;

    switch (channel) {
      case "whatsapp":
        return this.config.whatsapp.includes(String(identifier));
      case "telegram":
        return this.config.telegram.includes(Number(identifier));
      case "wechat":
        return this.config.wechat.includes(String(identifier));
      default:
        return false;
    }
  }

  /** Add an identifier to the allowlist for the given channel. */
  addAllowed(channel: ChannelName, identifier: string | number): void {
    switch (channel) {
      case "whatsapp":
        if (!this.config.whatsapp.includes(String(identifier))) {
          this.config.whatsapp.push(String(identifier));
        }
        break;
      case "telegram":
        if (!this.config.telegram.includes(Number(identifier))) {
          this.config.telegram.push(Number(identifier));
        }
        break;
      case "wechat":
        if (!this.config.wechat.includes(String(identifier))) {
          this.config.wechat.push(String(identifier));
        }
        break;
    }
  }

  /** Remove an identifier from the allowlist for the given channel. */
  removeAllowed(channel: ChannelName, identifier: string | number): void {
    switch (channel) {
      case "whatsapp":
        this.config.whatsapp = this.config.whatsapp.filter(
          (id) => id !== String(identifier),
        );
        break;
      case "telegram":
        this.config.telegram = this.config.telegram.filter(
          (id) => id !== Number(identifier),
        );
        break;
      case "wechat":
        this.config.wechat = this.config.wechat.filter(
          (id) => id !== String(identifier),
        );
        break;
    }
  }
}
