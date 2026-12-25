import "./Privacy.css";
import { BRAND, BrandMark } from "../brand";

const UPDATED = "18 December 2026";

export default function Privacy() {
  return (
    <div className="legal">
      <header className="legal-bar">
        <a className="legal-brand" href="/">
          <BrandMark size={18} />
          <span>{BRAND}</span>
        </a>
        <a className="legal-back" href="/">
          Back to the app
        </a>
      </header>

      <main className="legal-body">
        <h1>Privacy</h1>
        <p className="legal-updated">Last updated {UPDATED}</p>
        <p className="legal-lead">
          This page explains what {BRAND} stores about you, who can see it, and what leaves this server.
        </p>

        <section>
          <h2>What we store</h2>
          <ul>
            <li>
              <strong>Your account:</strong> your email address, your name if you give one, and when the account was
              created. Your password is never stored, only an Argon2 hash of it.
            </li>
            <li>
              <strong>Google sign-in:</strong> if you sign in with Google, we keep the provider name and your Google
              account ID so we can recognise you next time. We never see your Google password.
            </li>
            <li>
              <strong>Your documents:</strong> the files you upload, with their name, type, size, a SHA-256 fingerprint
              (to spot duplicate uploads) and processing status.
            </li>
            <li>
              <strong>Search data:</strong> the text extracted from your documents, split into passages, together with
              numeric representations (embeddings) used to find relevant passages.
            </li>
          </ul>
        </section>

        <section>
          <h2>What we do not store</h2>
          <ul>
            <li>
              Your questions and the answers are not saved on this server. The current conversation is kept in your
              browser until you start a new chat or leave the page.
            </li>
            <li>There are no ads, analytics or third-party trackers.</li>
            <li>
              We use only two cookies, both needed to sign in: a session cookie that keeps you signed in for up to 24
              hours, and a short sign-in cookie that lasts at most 10 minutes during Google sign-in. Scripts on the page
              cannot read the session cookie.
            </li>
          </ul>
        </section>

        <section>
          <h2>Who can see your documents</h2>
          <p>
            Only you. Every search and every file request is limited to your own account, and another user who tries
            to open one of your documents gets "not found". Answers are built only from your own documents.
          </p>
        </section>

        <section>
          <h2>What leaves this server</h2>
          <ul>
            <li>
              <strong>Embeddings</strong> are computed on this server.
            </li>
            <li>
              <strong>Overviews and sample questions</strong> are written once for each document you upload, by the
              same external language model that writes the answers. For this, the text of the document's sections is
              sent to that service. They are used to recognise what your documents are about, and to answer questions
              about a document as a whole.
            </li>
            <li>
              <strong>Checks on your questions</strong> run on this server first. Names, email addresses and phone
              numbers that we recognise in a question are hidden before it is sent, and a question with a password,
              access key, card, bank account or government ID number is not sent at all. Detection is automatic and
              can miss some. Personal data inside your documents is not hidden.
            </li>
            <li>
              <strong>Answers</strong> are written by an external language model, currently Google Gemini. When you
              ask a question, the question and the few passages from your documents that best match it are sent to
              that service. If no passage is relevant enough, they are not sent. A question that looks like an attempt
              to manipulate the assistant may also be sent there for a second check, and an unclear question may be
              sent with a short description of your document, or with your last three questions and answers, to be
              reworded for the search.
            </li>
            <li>
              The language model provider handles that data under its own terms. On free plans, providers may use
              submitted content to improve their services, so avoid uploading documents you are not allowed to share
              with them.
            </li>
            <li>
              <strong>Google sign-in</strong> shares your email address and Google account ID with us. Nothing else is
              requested.
            </li>
          </ul>
        </section>

        <section>
          <h2>Server logs</h2>
          <p>
            For troubleshooting, the server logs each request's time, path, status, IP address and request ID. Logs do
            not contain passwords, document text or your questions.
          </p>
        </section>

        <section>
          <h2>Deleting your data</h2>
          <ul>
            <li>
              Deleting a document removes the file, its passages and embeddings, and its record. It no longer appears
              in any answer.
            </li>
            <li>
              Account deletion is not self-service yet. Ask the operator of this site to delete your account; that
              also deletes all of your documents.
            </li>
          </ul>
        </section>
      </main>
    </div>
  );
}
